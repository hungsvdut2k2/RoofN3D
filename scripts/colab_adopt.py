"""Let scripts/colab.sh use a Colab machine that was started on the Colab web page.

`colab new` is often refused for fast GPUs while the web page still gets one. The colab tool
lists such a machine as `[?]` but cannot use it. This script saves its connection details
under our session name. Run it with the colab tool's own Python:

    ~/.local/share/uv/tools/google-colab-cli/bin/python scripts/colab_adopt.py
"""

from colab_cli.common import state
from colab_cli.state import SessionState

machines = state.client.list_assignments()
if len(machines) != 1:
    raise SystemExit(f"expected exactly one running machine, found {len(machines)}")
if state.store.get("roof3d"):
    raise SystemExit("the session roof3d already exists")

machine = machines[0]
state.store.add(
    SessionState(
        name="roof3d",
        token=machine.runtime_proxy_info.token,
        url=machine.runtime_proxy_info.url,
        endpoint=machine.endpoint,
        token_expires_at=machine.runtime_proxy_info.expires_at(),
        variant=machine.variant.name,
        accelerator=machine.accelerator.value,
        machine_shape=machine.machine_shape.name,
    )
)
print(f"roof3d is now {machine.endpoint}")
