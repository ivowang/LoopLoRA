"""Keep the original packed TRACE experiment separate from the native results."""
from .protocol import HERE, root


def native_ouro(tag):
    return tag == "ouro-trace" and (root()/"native-ouro.json").is_file()


def archive_name(tag):
    return "ouro-trace-native" if native_ouro(tag) else tag


def report_dir(tag):
    packed = tag == "ouro-trace" and not native_ouro(tag)
    return HERE/"report"/("ouro-trace-packed" if packed else tag)
