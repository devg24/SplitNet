#!/bin/bash
# Can this machine run the netem testbed without Docker?  Run on a Slurm GPU node
# (inside a job: srun --gres=gpu:1 --pty bash src/splitnet/networking/testbed/check_netem.sh) or in a Colab cell
# (!bash src/splitnet/networking/testbed/check_netem.sh). Prints DIRECT_OK and/or USERNS_OK at the end.
probe='import socket,time,threading
s=socket.socket(); s.bind(("127.0.0.1",0)); s.listen(); port=s.getsockname()[1]
threading.Thread(target=lambda: s.accept(), daemon=True).start()
t=time.perf_counter(); socket.create_connection(("127.0.0.1",port)).close()
print(f"TCP connect on lo: {(time.perf_counter()-t)*1000:.1f} ms (expect >= 20 ms with netem delay 10ms)")'
echo "GPU:"; python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "tc: $(command -v tc || echo MISSING)  unshare: $(command -v unshare || echo MISSING)"
echo "--- 1) tc netem on loopback, directly"
if tc qdisc replace dev lo root netem delay 10ms 2>&1; then
  python -c "$probe"; tc qdisc del dev lo root; echo DIRECT_OK
fi
echo "--- 2) unprivileged user + network namespace"
if unshare --user --map-root-user --net bash -c "ip link set lo up && tc qdisc add dev lo root netem delay 10ms rate 5mbit limit 70 && python -c '$probe' && python -c 'import torch;print(\"GPU visible inside namespace:\", torch.cuda.is_available())'" 2>&1; then
  echo USERNS_OK
fi
