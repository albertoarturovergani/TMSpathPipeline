"""Filter metadata for paired recordings whose EEG samples come from ASCII."""


def sync_ascii_filter_info(inst, params, *, lowpass_key=None):
    """Use the configured high-pass for the ASCII stream, leaving native EEG files alone.

    The EDF supplies the channel layout and timing. Its filter fields do not
    describe the replacement samples. This updates Info only. Pass a low-pass
    key after filtering to record the completed stage's upper cutoff.
    """
    if str(params.get("dataType", "")).upper() != "ASCII":
        return
    params.pop("TEP_edf_filter_metadata", None)  # Legacy session dictionaries
    highpass = params.get("l_freq", 0.1)
    highpass = 0.0 if highpass is None else float(highpass)
    lowpass = params.get(lowpass_key) if lowpass_key else None
    with inst.info._unlock():
        inst.info["highpass"] = highpass
        if lowpass is not None:
            inst.info["lowpass"] = float(lowpass)
