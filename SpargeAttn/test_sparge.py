import os
import torch
from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda

# 強烈建議先打開，讓錯誤指到真正 kernel 行
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

def run_test(B, H, N, D, topk=0.5, dtype=torch.bfloat16):
    print(f"\n[TEST] B={B}, H={H}, N={N}, D={D}, topk={topk}, dtype={dtype}")
    try:
        q = torch.randn(B, H, N, D, device="cuda", dtype=dtype)
        k = torch.randn(B, H, N, D, device="cuda", dtype=dtype)
        v = torch.randn(B, H, N, D, device="cuda", dtype=dtype)

        torch.cuda.synchronize()
        out = spas_sage2_attn_meansim_topk_cuda(q, k, v, topk=topk)
        torch.cuda.synchronize()

        print("  ✅ SUCCESS, output shape:", out.shape)
        return True

    except Exception as e:
        print("  ❌ FAILED:", e)
        return False


if __name__ == "__main__":
    torch.manual_seed(0)

    B = 1
    H = 12
    D = 128

    # 逐步測 N，這非常關鍵
    test_Ns = [
        512,
        1024,
        2048,
        4096,
        8192,
        16384,
        32768,   # WAN self-attn 等級
    ]

    for N in test_Ns:
        ok = run_test(B, H, N, D, topk=0.5,dtype=torch.float32)
        if not ok:
            print(f"\n💥 Kernel failed at N={N}, stopping further tests.")
            break
