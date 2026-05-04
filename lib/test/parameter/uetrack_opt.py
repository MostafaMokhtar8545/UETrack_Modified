from lib.test.parameter.uetrack import parameters as baseline_parameters

def parameters(yaml_name: str, **kwargs):
    """
    Routes parameter requests for the optimized subclass back to the baseline.
    Allows uetrack_opt to natively use uetrack_tiny.yaml and uetrack_small.yaml
    without duplicating configuration files.
    """
    return baseline_parameters(yaml_name, **kwargs)