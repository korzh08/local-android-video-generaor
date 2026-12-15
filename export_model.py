import math
import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        scale = math.log(10000.0) / max(half - 1, 1)
        freqs = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -scale)
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1)
        self.act = nn.SiLU()
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = h + self.time_proj(self.act(t_emb)).view(x.shape[0], -1, 1, 1, 1)
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.skip(x)


class TinyVideoUNet(nn.Module):
    def __init__(self, channels: int = 3, base: int = 32, time_dim: int = 128):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )
        self.in_conv = nn.Conv3d(channels, base, kernel_size=3, padding=1)
        self.down1 = ResBlock3D(base, base * 2, time_dim)
        self.pool = nn.AvgPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.mid = ResBlock3D(base * 2, base * 2, time_dim)
        self.up = nn.Upsample(scale_factor=(1, 2, 2), mode="nearest")
        self.up1 = ResBlock3D(base * 4, base, time_dim)
        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv3d(base, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)
        h0 = self.in_conv(x)
        h1 = self.down1(h0, t_emb)
        m = self.mid(self.pool(h1), t_emb)
        u = self.up(m)
        u = self.up1(torch.cat([u, h1], dim=1), t_emb)
        return self.out_conv(torch.relu(self.out_norm(u + h0)))


def export_onnx(output_path: str = "tiny_video_unet.onnx") -> None:
    model = TinyVideoUNet().eval()
    dummy_x = torch.randn(1, 3, 8, 128, 128, dtype=torch.float32)
    dummy_t = torch.tensor([10], dtype=torch.int64)
    torch.onnx.export(
        model,
        (dummy_x, dummy_t),
        output_path,
        input_names=["noisy_video", "timestep"],
        output_names=["pred_noise"],
        opset_version=17,
        do_constant_folding=True,
    )


if __name__ == "__main__":
    export_onnx()
  
