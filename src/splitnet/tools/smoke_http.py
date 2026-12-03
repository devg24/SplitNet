"""Weight-free end-to-end HTTP smoke check using a random model, never a utility result."""
import argparse
import json
from http.client import HTTPConnection
from pathlib import Path
import platform
import socket
import threading
import time

import torch
import uvicorn

from splitnet.networking.legacy_client import EdgeClient, PROFILES
from splitnet.models.vgg import CifarVGG11BN, EXPERIMENT_SPLITS
from splitnet.networking.transport import preprocess
import splitnet.networking.legacy_server as server
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/tmp/http_smoke"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    model = CifarVGG11BN().eval()
    # Process-local injection avoids a large temporary checkpoint. Production code is unchanged.
    server.load_model = lambda checkpoint, device: model
    server.checksum = lambda checkpoint: 'synthetic-random-model-no-pretrained-checkpoint'
    app = server.create_app(Path('synthetic-only'), torch.device('cpu'))
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    http = uvicorn.Server(uvicorn.Config(app, log_level='error'))
    thread = threading.Thread(target=http.run, kwargs={'sockets':[sock]}, daemon=True)
    thread.start()
    connection = None
    cases = []
    try:
        for _ in range(100):
            if http.started: break
            if not thread.is_alive(): raise RuntimeError('Smoke HTTP server exited')
            time.sleep(.05)
        if not http.started: raise TimeoutError('Smoke server did not start')
        connection = HTTPConnection('127.0.0.1', port, timeout=20)
        client = EdgeClient(model, torch.device('cpu'), connection)
        assert client.health()['checkpoint_sha256'].startswith('synthetic-')
        with torch.inference_mode():
            for count in (3, 1):
                images = torch.randint(0, 256, (count, 3, 32, 32), dtype=torch.uint8)
                choices = [('raw','uint8')] + [(p,q) for p in EXPERIMENT_SPLITS for q in ('fp32','fp16')]
                for mode, precision in choices:
                    actual, record = client.infer(images,mode,precision,PROFILES['unshaped'])
                    if mode=='raw': expected=model(preprocess(images))
                    else:
                        activation=model.edge(preprocess(images),mode)
                        if precision=='fp16': activation=activation.half().float()
                        expected=model.cloud(activation,mode)
                    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-5)
                    cases.append({'mode':mode,'precision':precision,'samples':count,
                                  'logits_match':True,'response_body_bytes':record['response_body_bytes']})
        out=args.output;out.mkdir(parents=True,exist_ok=True)
        result={'scope':'Synthetic random-model HTTP protocol smoke; not pretrained accuracy or final experiment reproduction',
                'python':platform.python_version(),'torch':torch.__version__,'device':'cpu',
                'cases':cases,'passed':True,'pretrained_or_frozen_decoder_reproduction':False}
        (out/'http_smoke.json').write_text(json.dumps(result,indent=2)+'\n')
        print(f'Passed {len(cases)} synthetic HTTP cases (raw, all pools, both precisions, full/partial batches).')
    finally:
        if connection: connection.close()
        http.should_exit=True
        thread.join(timeout=5)
        sock.close()


if __name__=='__main__': main()
