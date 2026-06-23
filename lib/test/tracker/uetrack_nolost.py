from lib.test.tracker.uetrack_opt import uetrack_opt


class uetrack_nolost(uetrack_opt):
    """
    No lost gate — identical to uetrack_opt in every way except
    the tracker never exports zeros. The model predicts a bounding
    box every frame regardless of confidence. Used as a lower-bound
    ablation: what does AUC look like with zero absence detection?

    Template update is identical to uetrack_opt.
    """

    def initialize(self, image, info: dict):
        result = super().initialize(image, info)
        # Disable zero-export so the model always outputs its prediction
        self.params._eval_force_zero = False
        return result


def get_tracker_class():
    return uetrack_nolost
