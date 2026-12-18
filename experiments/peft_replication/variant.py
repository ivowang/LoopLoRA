"""Keep the original packed TRACE experiment separate from the native results."""
from .protocol import HERE, TAGS, check, root


def native_ouro(tag):
    return tag == "ouro-trace" and (root()/"native-ouro.json").is_file()


def archive_name(tag):
    return "ouro-trace-native" if native_ouro(tag) else tag


def report_dir(tag):
    packed = tag == "ouro-trace" and not native_ouro(tag)
    return HERE/"report"/("ouro-trace-packed" if packed else tag)


def check_destination(tag, dest):
    """Allow scratch exports but keep canonical training and score tables isolated."""
    reserved = {(HERE/"report"/name).resolve() for name in (*TAGS, "ouro-trace-packed")}
    if dest.resolve() in reserved:
        check(dest.resolve() == report_dir(tag).resolve(), "Wrong experiment output directory")
