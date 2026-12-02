import subprocess
import sys

import pytest

# everything the pi imports to run the pipeline and the benches; none of it may pull in torch or tensorflow
RUNTIME = ["src.runtime.pipeline", "src.runtime.segmented", "src.encoder.policy", "src.measure.bench",
           "src.measure.bench_exits", "src.audio.mic", "src.actuators.client", "src.actuators.registry"]


@pytest.mark.parametrize("module", RUNTIME)
def test_runtime_module_does_not_import_torch(module):
    code = (f"import sys, importlib; importlib.import_module('{module}'); "
            "bad = [m for m in ('torch', 'tensorflow') if m in sys.modules]; print(','.join(bad))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "", f"{module} imports {out.stdout.strip()}"
