import math
import torch
import torch.nn as nn

def make_hadamard(n: int) -> torch.Tensor:
    """Membuat matriks Sylvester-Hadamard ternormalisasi ukuran n x n (n harus pangkat 2)."""
    H = torch.tensor([[1.0]])
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)

class ConstrainedMixer(nn.Module):
    """M = Lambda_2 * H * Lambda_1 sesuai Persamaan (1) di paper."""
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("H", make_hadamard(dim))
        self.lambda1 = nn.Parameter(torch.ones(dim))
        self.lambda2 = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., D]
        out = x * self.lambda1
        out = torch.matmul(out, self.H.T)
        return out * self.lambda2

class QuantumHeadBank(nn.Module):
    """
    Simulator Statevector 8-qubit di PyTorch CUDA untuk k heads secara paralel.
    Setiap head menerima d_h = 2 * n_q * L = 64 fitur.
    """
    def __init__(self, k_heads: int = 16, n_qubits: int = 8, n_layers: int = 4, m_obs: int = 32):
        super().__init__()
        self.k = k_heads
        self.nq = n_qubits
        self.L = n_layers
        self.dh = 2 * n_qubits * n_layers  # 64
        self.m = m_obs

        # Trainable affine encoding: a * x + b (inisialisasi sesuai Appendix A3.2)
        self.enc_a = nn.Parameter(torch.full((k_heads, n_layers, n_qubits, 2), math.pi))
        self.enc_b = nn.Parameter(torch.zeros(k_heads, n_layers, n_qubits, 2))

        # Variational Rx dan Entangler Rzz (open chain: nq - 1 = 7)
        self.theta_rx = nn.Parameter(0.1 * torch.randn(k_heads, n_layers, n_qubits))
        self.gamma_rzz = nn.Parameter(0.1 * torch.randn(k_heads, n_layers, n_qubits - 1))

        # Precompute tanda eigenvalue ZZ (+1 atau -1) untuk semua 2^nq basis state
        states = torch.arange(1 << n_qubits)
        bits = ((states.unsqueeze(1) >> torch.arange(n_qubits)) & 1).float()  # [256, 8]
        z_vals = 1.0 - 2.0 * bits  # |0> -> +1, |1> -> -1
        zz_signs = z_vals[:, :-1] * z_vals[:, 1:]  # [256, 7] untuk pasangan tetangga
        self.register_buffer("z_vals", z_vals)       # [256, 8]
        self.register_buffer("zz_signs", zz_signs)   # [256, 7]

        # Learned Readout per head: [k, d_h, n_meas]
        # 32 observabel per head: 8 X + 8 Y + 8 Z + 7 ZZ + 1 I
        self.n_meas = 3 * n_qubits + (n_qubits - 1) + 1  # 32 observabel
        self.readout = nn.Parameter(0.1 * torch.randn(k_heads, self.dh, self.n_meas))

    def _apply_1q_gate(self, psi: torch.Tensor, q: int, u00, u01, u10, u11):
        # psi: [N, k, 2^nq] -> reshape untuk mengisolasi qubit q
        N, k, _ = psi.shape
        psi = psi.view(N, k, 1 << (self.nq - 1 - q), 2, 1 << q)
        p0, p1 = psi[..., 0, :], psi[..., 1, :]
        # Broadcast u: [N, k, 1, 1]
        u00, u01 = u00.unsqueeze(-1).unsqueeze(-1), u01.unsqueeze(-1).unsqueeze(-1)
        u10, u11 = u10.unsqueeze(-1).unsqueeze(-1), u11.unsqueeze(-1).unsqueeze(-1)
        new_p0 = u00 * p0 + u01 * p1
        new_p1 = u10 * p0 + u11 * p1
        return torch.stack([new_p0, new_p1], dim=3).view(N, k, 1 << self.nq)

    def forward(self, x: torch.Tensor, return_state: bool = False):
        # x: [..., D] (misal [B, T, D] atau [N, D]) -> flatten ke [N, k, L, nq, 2]
        orig_shape = x.shape
        D = orig_shape[-1]
        N = x.numel() // D
        x_in = x.reshape(N, self.k, self.L, self.nq, 2)
        angles = x_in * self.enc_a.unsqueeze(0) + self.enc_b.unsqueeze(0)

        # Inisialisasi |00000000> di CUDA (complex64)
        psi = torch.zeros((N, self.k, 1 << self.nq), dtype=torch.complex64, device=x.device)
        psi[..., 0] = 1.0 + 0.0j

        for l in range(self.L):
            # 1. Dense Angle Encoding (Ry lalu Rz) & Variational Rx
            for q in range(self.nq):
                # Ry(a_y)
                ay = angles[:, :, l, q, 0] * 0.5
                cy, sy = torch.cos(ay), torch.sin(ay)
                psi = self._apply_1q_gate(psi, q, cy, -sy, sy, cy)

                # Rz(a_z)
                az = angles[:, :, l, q, 1] * 0.5
                ez_neg = torch.complex(torch.cos(az), -torch.sin(az))
                ez_pos = torch.complex(torch.cos(az), torch.sin(az))
                psi = self._apply_1q_gate(psi, q, ez_neg, torch.zeros_like(az), torch.zeros_like(az), ez_pos)

                # Rx(theta)
                tx = self.theta_rx[:, l, q].unsqueeze(0).expand(N, -1) * 0.5
                cx = torch.cos(tx)
                isx = torch.complex(torch.zeros_like(tx), -torch.sin(tx))
                psi = self._apply_1q_gate(psi, q, cx, isx, isx, cx)

            # 2. Open-chain Rzz entanglers (diagonal di basis komputasi -> sangat cepat!)
            # gamma: [k, 7], zz_signs: [256, 7] -> phase: [k, 256]
            phase = -0.5 * torch.matmul(self.gamma_rzz[:, l, :], self.zz_signs.T)
            psi = psi * torch.complex(torch.cos(phase), torch.sin(phase)).unsqueeze(0)

        # 3. Pengukuran ekspektasi Pauli X, Y, Z, ZZ, dan I (32 observabel)
        # - Basis X & Y dari koherensi antar-komponen |0>_q dan |1>_q:
        #   <X_q> = 2 * Re(<p0|p1>), <Y_q> = 2 * Im(<p0|p1>)
        exp_x_list, exp_y_list = [], []
        for q in range(self.nq):
            psi_q = psi.view(N, self.k, 1 << (self.nq - 1 - q), 2, 1 << q)
            p0, p1 = psi_q[..., 0, :], psi_q[..., 1, :]
            overlap = (p0.conj() * p1).sum(dim=(-2, -1))  # [N, k]
            exp_x_list.append(2.0 * overlap.real)
            exp_y_list.append(2.0 * overlap.imag)
        exp_x = torch.stack(exp_x_list, dim=-1)         # [N, k, 8]
        exp_y = torch.stack(exp_y_list, dim=-1)         # [N, k, 8]

        # - Basis Z, ZZ, dan I dari probabilitas |psi|^2:
        probs = (psi.real ** 2 + psi.imag ** 2)         # [N, k, 256]
        exp_z = torch.matmul(probs, self.z_vals)        # [N, k, 8]
        exp_zz = torch.matmul(probs, self.zz_signs)     # [N, k, 7]
        exp_i = torch.ones((N, self.k, 1), device=x.device, dtype=probs.dtype)

        phi = torch.cat([exp_x, exp_y, exp_z, exp_zz, exp_i], dim=-1)  # [N, k, 32]

        # 4. Learned Readout: [N, k, 32] x [k, 64, 32]^T -> [N, k, 64]
        out = torch.einsum("nkm,kdm->nkd", phi, self.readout).reshape(orig_shape)
        if return_state:
            return out, psi, phi
        return out

class MultiHeadQNNBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 1024,
        n_qubits: int = 8,
        n_layers: int = 4,
        attention_type: str = "full_attention",
    ):
        super().__init__()
        dh = 2 * n_qubits * n_layers
        if hidden_dim % dh != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) harus habis dibagi 2*n_qubits*n_layers ({dh}).")
        k_heads = hidden_dim // dh  # 16
        self.attention_type = attention_type
        self.m1 = ConstrainedMixer(hidden_dim)
        self.qnn = QuantumHeadBank(k_heads=k_heads, n_qubits=n_qubits, n_layers=n_layers)
        self.m2 = ConstrainedMixer(hidden_dim)
        self.alpha = nn.Parameter(torch.tensor(0.5))  # untuk interpolasi residual

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        # Simpan tipe data asli (misal float16/bfloat16) dari LLM
        orig_dtype = hidden_states.dtype
        x = hidden_states.float()

        g_x = self.m2(self.qnn(torch.tanh(self.m1(x))))
        y = x + self.alpha * g_x

        # Format output mengikuti ekspektasi layer Decoder Hugging Face
        return y.to(orig_dtype)


class _RMSNorm(nn.Module):
    """Fallback RMSNorm ringan untuk kompatibilitas lintas versi PyTorch."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class ClassicalMLPBlock(nn.Module):
    """
    Classical Matched-Parameter Baseline (~39.937 parameter untuk D=1024, selisih +64 param / +0.16%
    terhadap MultiHeadQNNBlock 39.873 parameter):
    Pre-RMSNorm -> Bottleneck Linear(D -> r) -> SiLU -> Linear(r -> D) + gated residual alpha.
    """
    def __init__(
        self,
        hidden_dim: int = 1024,
        bottleneck_dim: int | None = None,
        target_params: int = 39873,
        attention_type: str = "full_attention",
    ):
        super().__init__()
        if bottleneck_dim is None:
            # Total params = hidden_dim (RMSNorm) + 2 * hidden_dim * r (fc1, fc2) + 1 (alpha)
            bottleneck_dim = max(1, round((target_params - hidden_dim - 1) / (2 * hidden_dim)))

        self.attention_type = attention_type
        self.bottleneck_dim = bottleneck_dim
        norm_cls = getattr(nn, "RMSNorm", _RMSNorm)
        self.norm = norm_cls(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, bottleneck_dim, bias=False)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(bottleneck_dim, hidden_dim, bias=False)
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        orig_dtype = hidden_states.dtype
        x = hidden_states.float()

        g_x = self.fc2(self.act(self.fc1(self.norm(x))))
        y = x + self.alpha * g_x

        return y.to(orig_dtype)