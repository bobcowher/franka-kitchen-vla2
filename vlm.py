import math
import os
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForImageTextToText
import torch.nn as nn
from torchinfo import summary


# Saved with every checkpoint; one trained with done on the joint-text pass would load silently and misbehave.
DONE_INPUT = "image_and_prompt"
# The linear layers LoRA wraps: every attention and MLP projection across text, vision, and connector.
TEXT_LORA = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
VISION_LORA = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
CONNECTOR_LORA = ("proj",)


def scale_grad(x, scale):
    """Identity forward; backward passes scale times the gradient."""
    return x.detach() + scale * (x - x.detach())


class VisionLanguageModel:

    def __init__(self, vlm_config, num_actions, chunk_size=1, done_hidden_dim=756, control_hidden_dim=756, lora_rank=16, lora_alpha=32, done_grad_scale=0.1, joint_bounds=None):

        torch.manual_seed(123)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config = vlm_config
        self.num_actions = num_actions
        self.chunk_size = chunk_size
        # Share of done's gradient that reaches the LoRA; 0.0 starved microwave of door-angle features (run 149), 0.1 fixed it (151).
        self.done_grad_scale = done_grad_scale
        # Per-joint min/max from the training dataset; eval-only models restore them from the checkpoint.
        if joint_bounds is not None:
            self.joint_min = torch.as_tensor(joint_bounds[0], dtype=torch.float32, device=self.device)
            self.joint_max = torch.as_tensor(joint_bounds[1], dtype=torch.float32, device=self.device)
        else:
            self.joint_min = self.joint_max = None
        self.processor = AutoProcessor.from_pretrained(
                self.config["model_id"],
                revision=self.config["revision"]
                )

        self.processor.tokenizer.padding_side = "left"

        self.model = AutoModelForImageTextToText.from_pretrained(
                self.config["model_id"],
                revision=self.config["revision"],
                dtype=getattr(torch, self.config["dtype"])
                )
       

        for param in self.model.parameters():
            param.requires_grad = False

        # After the freeze, so the new adapters are the only trainable weights in the backbone; the rest stays frozen bf16.
        add_lora(self.model.model.text_model, TEXT_LORA, lora_rank, lora_alpha)
        add_lora(self.model.model.vision_model, VISION_LORA, lora_rank, lora_alpha)
        add_lora(self.model.model.connector, CONNECTOR_LORA, lora_rank, lora_alpha)

        # One flat output per action in the chunk; forward reshapes it to (chunk, actions).
        self.model.lm_head = RobotControlOutputHead(vla_output_dim=self.config["emb_dim"],
                                                    n_actions=num_actions * chunk_size,
                                                    hidden_dim=control_hidden_dim)
        # The HF forward never calls it; our forward runs it on the last hidden state.
        self.model.done_head = DoneHead(vla_output_dim=self.config["emb_dim"], 
                                        hidden_dim=done_hidden_dim)

        self.model.to(self.device)

        self.checkpoint_path = "checkpoints/smolvlm2.pth"

        summary(self.model, depth=2) 


    def save_the_model(self, checkpoint_path=None):
        if checkpoint_path == None:
            checkpoint_path = self.checkpoint_path

        if self.joint_min is None or self.joint_max is None:
            raise ValueError("Cannot save a model without joint_bounds.")

        # The frozen backbone comes back from from_pretrained, so only save what trains.
        trainable = {name: param.detach().cpu()
                     for name, param in self.model.named_parameters()
                     if param.requires_grad}

        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
        torch.save({
            "revision": self.config["revision"],
            "done_input": DONE_INPUT,
            "joint_min": self.joint_min.cpu(),
            "joint_max": self.joint_max.cpu(),
            "trainable": trainable,
        }, checkpoint_path)
        print(f"Saved model checkpoint at {checkpoint_path}")


    def load_the_model(self, checkpoint_path=None):
        if checkpoint_path == None:
            checkpoint_path = self.checkpoint_path

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if checkpoint["revision"] != self.config["revision"]:
            raise ValueError(
                f"{checkpoint_path} was trained on revision {checkpoint['revision']}, "
                f"but this model is {self.config['revision']}")
        if checkpoint.get("done_input") != DONE_INPUT:
            raise ValueError(
                f"{checkpoint_path} trained done on {checkpoint.get('done_input', 'the joint-text pass')}, "
                f"but this model feeds it {DONE_INPUT}")
        if "joint_min" not in checkpoint or "joint_max" not in checkpoint:
            raise ValueError(f"{checkpoint_path} has no joint_min/joint_max bounds.")

        self.joint_min = torch.as_tensor(checkpoint["joint_min"], dtype=torch.float32, device=self.device)
        self.joint_max = torch.as_tensor(checkpoint["joint_max"], dtype=torch.float32, device=self.device)

        # strict=False because the frozen params are missing by design.
        result = self.model.load_state_dict(checkpoint["trainable"], strict=False)
        if result.unexpected_keys:
            raise ValueError(
                f"{checkpoint_path} has parameters this model does not: "
                f"{result.unexpected_keys}")
        missing = {name for name, param in self.model.named_parameters() if param.requires_grad} & set(result.missing_keys)
        if missing:
            raise ValueError(f"{checkpoint_path} lacks trained parameters: {sorted(missing)}")
        print(f"Successfully loaded weights from {checkpoint_path}")


    def _add_joint_state(self, prompts, joint_pos):
        """Append joint positions as 0-99 integer bins: ~25 tokens, equal resolution per joint."""
        if self.joint_min is None or self.joint_max is None:
            raise ValueError("joint_bounds are not set; train with a dataset or call load_the_model() first.")
        lo, hi = self.joint_min.to(joint_pos.device), self.joint_max.to(joint_pos.device)
        bins = ((joint_pos - lo) / (hi - lo).clamp(min=1e-6) * 99).round().clamp(0, 99).int().tolist()
        return [f"{p}. Joints: {' '.join(map(str, b))}" for p, b in zip(prompts, bins)]


    def forward(self, images, prompts, joint_pos):
        """Action chunks from image, prompt and joints; done logits from a second pass without the joints."""
        outputs = self._backbone(images, self._add_joint_state(prompts, joint_pos))
        actions = outputs.logits[:, -1, :].float().view(len(prompts), self.chunk_size, self.num_actions)
        # Done never sees the joint text, so it has to read the scene rather than the arm pose (probe 4, run 151).
        # Reuse the first pass's vision+connector features so SigLIP runs once per batch instead of twice.
        features = self._backbone(images, prompts, image_features=outputs.image_hidden_states).hidden_states[-1][:, -1, :]
        done = self.model.done_head(scale_grad(features, self.done_grad_scale)).squeeze(-1)
        return actions, done


    def _backbone(self, images, prompts, image_features=None):
        """One pass of the VLM over image + prompt; returns the HF outputs with hidden states."""
        text_batch = []

        for prompt in prompts:
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                    ],
                }]
            # Non-empty processor_kwargs stops SmolVLM leaking video kwargs into a warning.
            text = self.processor.apply_chat_template(
                messages, add_generation_prompt=True,
                processor_kwargs={"do_image_splitting": False})
            text_batch.append(text)
        
        image_batch = [[image] for image in images]



        inputs = self.processor(text=text_batch, images=image_batch, return_tensors="pt", padding=True, do_image_splitting=False,
                                do_resize=False)
        if image_features is not None:
            # The processor still needs images above to emit the <image> placeholder tokens; drop pixel tensors and pass cached features.
            inputs.pop("pixel_values")
            inputs.pop("pixel_attention_mask", None)
            inputs = inputs.to(self.device)
            inputs["mm_encoder_outputs"] = {"image": image_features}
        else:
            inputs = inputs.to(self.device, dtype=self.model.dtype)

        # Runs matmuls in bf16 so the fp32 and bf16 layers can mix; gradients still land on fp32 weights.
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            return self.model(**inputs, output_hidden_states=True)


    @torch.no_grad
    def predict(self, images, prompts, joint_pos):
        """Clamped action chunks and the done probability, for running the policy."""
        actions, done = self.forward(images, prompts, joint_pos)
        return torch.clamp(actions, -1, 1), torch.sigmoid(done)



class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update: W x + (alpha/r) B A x, with B starting at zero."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        # fp32 so Adam's small updates aren't rounded away; autocast bridges them to the bf16 base.
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)  # starts as exactly the pretrained layer

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.scale


def add_lora(module, names, rank, alpha):
    """Adapters on every linear layer in module with one of these names; everything else in it stays frozen."""
    for parent in list(module.modules()):
        for name in names:
            if isinstance(getattr(parent, name, None), nn.Linear):
                setattr(parent, name, LoRALinear(getattr(parent, name), rank, alpha))


class DoneHead(nn.Module):

    def __init__(self, vla_output_dim, hidden_dim=756):
        super().__init__()
        # Same depth and width as RobotControlOutputHead; it deployed more than the 256-wide head (runs 94/96 vs 80/81).
        self.compression_layer = nn.Linear(vla_output_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.compression_layer(x.float()))
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.output(x)


class RobotControlOutputHead(nn.Module):
    
    def __init__(self,
                 vla_output_dim,
                 hidden_dim=756,
                 n_actions=9
                 ):
        super().__init__()

        self.compression_layer = nn.Linear(vla_output_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, n_actions)

    def forward(self, x):
        x = F.relu(self.compression_layer(x))
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.output(x)
        return x




