# Copied from the training notebook
import torch
import torch.nn as nn
import torchvision
from torchvision.models import ResNet50_Weights
from transformers import ViTModel
from transformers.modeling_outputs import ImageClassifierOutput
import inspect


def _get_vit_blocks(vit):
    """Return the list of transformer blocks regardless of transformers version."""
    for path in ("layers", "encoder.layer", "layer", "blocks"):   # "layers" = transformers>=5
        obj = vit
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            continue
    raise AttributeError("Could not locate ViT transformer blocks in this transformers version.")


class CrossAttentionFusion(nn.Module):
    """
    CAF module: fuses the CNN skip stream (local features) with the ViT stream (global features).

      CNN tokens (196)  --query-->  attend over ViT tokens (197)   -> local features enriched with global context
      ViT tokens (197)  --query-->  attend over CNN tokens (196)   -> global tokens enriched with local detail

    Each direction is pre-norm + residual. The enriched CNN tokens are mean-pooled, the enriched ViT
    [CLS] token is taken, and the two 768-d vectors are concatenated and mixed into one fused vector.
    """
    def __init__(self, dim=768, heads=8, dropout=0.1):
        super().__init__()
        self.norm_c = nn.LayerNorm(dim)
        self.norm_v = nn.LayerNorm(dim)
        self.cnn_to_vit = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.vit_to_cnn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.out_norm_c = nn.LayerNorm(dim)
        self.out_norm_v = nn.LayerNorm(dim)
        self.fuse = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, cnn_tokens, vit_tokens):
        c = self.norm_c(cnn_tokens)
        v = self.norm_v(vit_tokens)

        c_att, _ = self.cnn_to_vit(c, v, v, need_weights=False)   # CNN queries, ViT keys/values
        v_att, _ = self.vit_to_cnn(v, c, c, need_weights=False)   # ViT queries, CNN keys/values

        c_out = self.out_norm_c(cnn_tokens + c_att)               # (B, 196, 768)
        v_out = self.out_norm_v(vit_tokens + v_att)               # (B, 197, 768)

        pooled_cnn = c_out.mean(dim=1)                            # (B, 768) global average of local tokens
        vit_cls = v_out[:, 0]                                     # (B, 768) enriched [CLS]
        return self.fuse(torch.cat([pooled_cnn, vit_cls], dim=1)) # (B, 768)


class ResNetViTCAF(nn.Module):
    """
    ResNet50 (stem..layer3) -> feature map F (1024 x 14 x 14), which then forks:

      (a) tokenize & flatten -> [CLS] + pos-embed -> pretrained ViT-B/16 blocks -> ViT tokens
      (b) skip stream: F -> 1x1 projection -> tokens (+ own position embedding) -> CNN tokens

    CAF(CNN tokens, ViT tokens) -> fused vector -> linear classifier head.
    """
    def __init__(self, vit_model_name, num_labels, vit_unfreeze_layers=2,
                 unfreeze_resnet_layer3=True, dropout=0.25,
                 caf_heads=8, caf_dropout=0.1):
        super().__init__()

        # ---------- ResNet50 backbone ----------
        rn = torchvision.models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.stem = nn.Sequential(rn.conv1, rn.bn1, rn.relu, rn.maxpool)
        self.layer1 = rn.layer1
        self.layer2 = rn.layer2
        self.layer3 = rn.layer3          # (B, 1024, 14, 14) for 224x224 input
        del rn                           # layer4 / avgpool / fc are not used

        # plain tuple (NOT nn.ModuleList): registering these modules a second time would make every
        # frozen weight appear under two names and break safetensors checkpoint saving
        self._frozen_cnn = (self.stem, self.layer1, self.layer2)
        for m in self._frozen_cnn:
            for p in m.parameters():
                p.requires_grad = False
        for p in self.layer3.parameters():
            p.requires_grad = unfreeze_resnet_layer3

        # ---------- Pretrained ViT pieces ----------
        vit = ViTModel.from_pretrained(vit_model_name, add_pooling_layer=False)
        hidden = vit.config.hidden_size                       # 768

        self.cls_token = nn.Parameter(vit.embeddings.cls_token.detach().clone())              # (1, 1, 768)
        self.pos_embed = nn.Parameter(vit.embeddings.position_embeddings.detach().clone())    # (1, 197, 768)
        # separate copy of the patch position embeddings for the skip stream (starts identical, trains independently)
        self.skip_pos_embed = nn.Parameter(vit.embeddings.position_embeddings[:, 1:].detach().clone())  # (1, 196, 768)
        self.blocks = nn.ModuleList(list(_get_vit_blocks(vit)))                               # 12 blocks
        self.norm = vit.layernorm
        del vit
        # transformers>=5 blocks take (hidden_states, attention_mask); older ones take only hidden_states
        self._block_takes_mask = "attention_mask" in inspect.signature(self.blocks[0].forward).parameters

        # ---------- (a) ViT stream tokenizer ----------
        self.proj = nn.Conv2d(1024, hidden, kernel_size=1)
        self.token_dropout = nn.Dropout(dropout)

        # ---------- (b) CNN skip stream tokenizer ----------
        self.skip_proj = nn.Conv2d(1024, hidden, kernel_size=1)

        # Freeze ViT, then unfreeze last N blocks + final norm
        for p in self.blocks.parameters():
            p.requires_grad = False
        for blk in self.blocks[-vit_unfreeze_layers:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.norm.parameters():
            p.requires_grad = True

        # ---------- CAF + linear classifier head ----------
        self.caf = CrossAttentionFusion(hidden, heads=caf_heads, dropout=caf_dropout)
        self.classifier = nn.Sequential(                       # linear classifier head
            nn.Dropout(dropout),
            nn.Linear(hidden, num_labels),
        )

    def train(self, mode=True):
        super().train(mode)
        # keep BatchNorm of the frozen CNN stages in eval mode (no running-stat drift)
        for stage in self._frozen_cnn:
            for m in stage.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, pixel_values=None, labels=None):
        # ---- ResNet backbone -> intermediate feature map ----
        f = self.stem(pixel_values)
        f = self.layer1(f)
        f = self.layer2(f)
        f = self.layer3(f)                                         # (B, 1024, 14, 14)

        # ---- (b) skip stream: feature map -> CNN tokens ----
        cnn_tokens = self.skip_proj(f).flatten(2).transpose(1, 2)  # (B, 196, 768)
        cnn_tokens = cnn_tokens + self.skip_pos_embed

        # ---- (a) tokenize & flatten -> ViT blocks ----
        x = self.proj(f).flatten(2).transpose(1, 2)                # (B, 196, 768)
        if x.shape[1] != self.pos_embed.shape[1] - 1:
            raise ValueError(
                f'Got {x.shape[1]} tokens but ViT position embeddings expect '
                f'{self.pos_embed.shape[1] - 1}. Use 224x224 inputs.'
            )
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)                             # (B, 197, 768)
        x = self.token_dropout(x + self.pos_embed)
        for blk in self.blocks:
            out = blk(x, None) if self._block_takes_mask else blk(x)
            x = out[0] if isinstance(out, (tuple, list)) else out
        vit_tokens = self.norm(x)                                  # (B, 197, 768)

        # ---- CAF -> classifier head ----
        fused = self.caf(cnn_tokens, vit_tokens)                   # (B, 768)
        logits = self.classifier(fused)
        return ImageClassifierOutput(logits=logits)
