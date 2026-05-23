#!/usr/bin/env python3
"""
End-to-end test of the running TRELLIS.2 Gradio server.

Drives a generation through the web API exactly as the browser UI does:
connects with gradio_client, finds the image-to-3D endpoint, submits a 512
generation on a bundled sample image, and checks that a preview is returned.
This exercises the full server path -- request handling, the VRAM-governor
wrapper around pipeline.run, generation, render_snapshot and HTML assembly.
"""
import sys
import time
import traceback

from gradio_client import Client, handle_file

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:7860"
IMG = "assets/example_image/T.png"


def main():
    print("connecting to", URL, flush=True)
    client = Client(URL, verbose=False)

    try:
        api = client.view_api(return_format="dict", print_info=False)
    except TypeError:
        api = client.view_api(return_format="dict")
    named = api.get("named_endpoints", {}) if isinstance(api, dict) else {}
    print("named endpoints:", list(named.keys()), flush=True)

    # locate the image-to-3D endpoint
    target = None
    for name, info in named.items():
        params = info.get("parameters", info.get("inputs", []))
        if "image_to_3d" in name or len(params) >= 14:
            target = name
            print("  endpoint %s has %d parameters" % (name, len(params)),
                  flush=True)
            break
    if target is None:
        print("named endpoints detail:", named, flush=True)
        print("SERVER_TEST_RESULT: FAIL (image_to_3d endpoint not found)",
              flush=True)
        return 1
    print("using generate endpoint:", target, flush=True)

    # app.py image_to_3d args: image, seed, resolution, then 12 sampler params
    args = [handle_file(IMG), 0, "512",
            7.5, 0.7, 12, 5.0,     # sparse-structure sampler
            7.5, 0.5, 12, 3.0,     # shape-SLat sampler
            1.0, 0.0, 12, 3.0]     # texture-SLat sampler
    print("submitting 512 generation through the web API ...", flush=True)
    t0 = time.time()
    result = client.predict(*args, api_name=target)
    dt = time.time() - t0
    print("generation returned in %.1fs" % dt, flush=True)

    html = ""
    if isinstance(result, (tuple, list)) and result:
        html = str(result[-1])
    elif isinstance(result, str):
        html = result
    print("preview output length: %d chars" % len(html), flush=True)
    ok = ("previewer-container" in html) or (len(html) > 500)
    print("SERVER_TEST_RESULT:", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        print("SERVER_TEST_RESULT: FAIL", flush=True)
        traceback.print_exc()
        sys.exit(1)
