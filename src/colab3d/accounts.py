"""Named Google identities. The Google CLI owns credentials and refresh."""
import os
import re
from pathlib import Path

from .common import read_json, write_json


def base():
    from .jobs import root

    return root() / "accounts"


def path(name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}", name):
        raise ValueError("Invalid Colab profile name.")
    if name == "default":
        raise ValueError("The default profile is reserved for Colab CLI authentication.")
    return base() / name


def add(name, adc):
    source = Path(adc).expanduser().resolve()
    if not source.is_file():
        raise ValueError("Provide the path to an ADC file created with Google tools.")
    target = path(name)
    target.mkdir(parents=True, mode=0o700, exist_ok=True)
    # Persist the credential reference only, without opening or exporting it.
    write_json(target / "profile.json", {"adc_file": str(source)})
    return {"name": name, "auth": "adc", "configured": True}


def resolve(name):
    target = path(name)
    config = target / "profile.json"
    if not config.is_file():
        raise ValueError(f"Unknown Colab profile {name}.")
    adc = Path(read_json(config)["adc_file"])
    if not adc.is_file():
        raise ValueError(f"ADC file missing for profile {name}.")
    return ["--auth", "adc", "--config", str(target / "sessions.json")], {
        **os.environ, "GOOGLE_APPLICATION_CREDENTIALS": str(adc),
    }


def list_profiles():
    items = [{"name": "default", "auth": "Colab CLI", "configured": True}]
    for config in sorted(base().glob("*/profile.json")):
        items.append({"name": config.parent.name, "auth": "adc",
                      "configured": Path(read_json(config)["adc_file"]).is_file()})
    return items
