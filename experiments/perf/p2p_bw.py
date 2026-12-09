# Peer copy and NCCL all_reduce bandwidth between the GPUs of one machine.
# Usage: python p2p_bw.py            (pairwise copies, one process)
#        torchrun --nproc_per_node=N p2p_bw.py nccl
import os
import sys
import time
import torch


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "nccl":
        import torch.distributed as dist
        r = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(r)
        dist.init_process_group("nccl")
        for mb in (64, 512):
            x = torch.ones(mb * 2**20 // 4, device="cuda")
            for _ in range(5):
                dist.all_reduce(x)
            torch.cuda.synchronize()
            t = time.perf_counter()
            n = 20
            for _ in range(n):
                dist.all_reduce(x)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t) / n
            w = dist.get_world_size()
            busbw = mb / 1024 * 2 * (w - 1) / w / dt
            if r == 0:
                print(f"all_reduce world={w} {mb} MB: {dt*1e3:.2f} ms, busbw {busbw:.1f} GB/s", flush=True)
        dist.destroy_process_group()
        return
    n = torch.cuda.device_count()
    print("devices", n, [torch.cuda.get_device_name(i) for i in range(n)])
    print("cc", torch.cuda.get_device_capability(0), "torch", torch.__version__, "nccl", torch.cuda.nccl.version())
    for i in range(n):
        print(i, "peer", [torch.cuda.can_device_access_peer(i, j) if i != j else "-" for j in range(n)])
    nb = 1 << 30
    for i in range(n):
        row = []
        for j in range(n):
            if i == j:
                row.append("   -  ")
                continue
            a = torch.empty(nb, dtype=torch.uint8, device=i)
            b = torch.empty(nb, dtype=torch.uint8, device=j)
            for _ in range(3):
                b.copy_(a)
            torch.cuda.synchronize(i)
            torch.cuda.synchronize(j)
            t = time.perf_counter()
            for _ in range(10):
                b.copy_(a)
            torch.cuda.synchronize(i)
            torch.cuda.synchronize(j)
            row.append(f"{10 * nb / 2**30 / (time.perf_counter() - t):6.1f}")
            del a, b
        print(f"copy GB/s from {i}:", " ".join(row), flush=True)


if __name__ == "__main__":
    main()
