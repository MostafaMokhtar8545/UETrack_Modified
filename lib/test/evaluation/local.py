from lib.test.evaluation.environment import EnvSettings

def local_env_settings():
    settings = EnvSettings()

    # Set your local paths here.

    settings.davis_dir = ''
    settings.got10k_lmdb_path = '/workspace/data/got10k_lmdb'
    settings.got10k_path = '/workspace/data/got10k'
    settings.got_packed_results_path = ''
    settings.got_reports_path = ''
    settings.lasot_extension_subset_path = '/workspace/data/lasot_extension_subset'
    settings.lasot_lmdb_path = '/workspace/data/lasot_lmdb'
    settings.lasot_path = '/workspace/data/lasot'
    settings.lasotlang_path = '/workspace/data/lasot'
    settings.network_path = '/workspace/test/networks'    # Where tracking networks are stored.
    settings.nfs_path = '/workspace/data/nfs'
    settings.otb_path = '/workspace/data/OTB2015'
    settings.otblang_path = '/workspace/data/otb_lang'
    settings.prj_dir = '/workspace'
    settings.result_plot_path = '/workspace/test/result_plots'
    settings.results_path = '/workspace/test/tracking_results'    # Where to store tracking results
    settings.save_dir = '/workspace'
    settings.segmentation_path = '/workspace/test/segmentation_results'
    settings.tc128_path = '/workspace/data/TC128'
    settings.tn_packed_results_path = ''
    settings.tnl2k_path = '/workspace/data/tnl2k/test'
    settings.tpl_path = ''
    settings.trackingnet_path = '/workspace/data/trackingnet'
    settings.uav_path = '/workspace/data/UAV123'
    settings.vot_path = '/workspace/data/VOT2019'
    settings.youtubevos_dir = ''

    return settings

