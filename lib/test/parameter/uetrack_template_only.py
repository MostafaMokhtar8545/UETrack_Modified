from lib.test.parameter.uetrack import parameters as baseline_parameters


def parameters(yaml_name: str, **kwargs):
    """
    Routes parameter requests for uetrack_template_only back to the baseline.
    Allows this tracker to natively use uetrack_small.yaml without duplication.
    """
    return baseline_parameters(yaml_name, **kwargs)
