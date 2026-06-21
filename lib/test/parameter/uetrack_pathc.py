from lib.test.parameter.uetrack import parameters as baseline_parameters

def parameters(yaml_name: str, **kwargs):
    """Routes uetrack_pathc to the same baseline parameters as uetrack_opt."""
    return baseline_parameters(yaml_name, **kwargs)
