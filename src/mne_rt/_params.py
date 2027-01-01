"""A modality's parameters from the deprecated ``config_file=`` (until 1.6)."""

from copy import deepcopy
from warnings import warn

from mne_rt._naming import split_modality


def _containers_copied(value):
    """Dicts and lists copied, so no entry changes another's or the caller's;
    what they hold otherwise (a model, a sender, MNE's Info or Forward, which
    subclass dict) is kept, not copied."""
    if type(value) is dict:
        return {k: _containers_copied(v) for k, v in value.items()}
    if type(value) is list:
        return [_containers_copied(v) for v in value]
    return value


# Parameters renamed in 1.4, by modality: the old name still works until 1.6.
_RENAMED = {"source_power": {"method": "inverse_method"}}


def _renamed(base, entry):
    """``entry`` with a renamed parameter's old name replaced, with a FutureWarning."""
    renames = _RENAMED.get(base, {})
    old = [k for k in entry if k in renames]
    if not old:
        return entry
    from mne_rt._modality import _outside_stacklevel

    for key in old:
        new = renames[key]
        if new in entry:
            raise ValueError(f"{base}: {key!r} and {new!r} are the same parameter; give {new!r}.")
        warn(
            f"{base}'s `{key}` is now `{new}`; `{key}` will be removed in 1.6.",
            FutureWarning,
            stacklevel=_outside_stacklevel(),
        )
    return {renames.get(k, k): v for k, v in entry.items()}


# Built-in modalities' estimate options, which an instance replaces rather than merges.
_WHOLE = frozenset({"method_kw", "psd_method_kw"})


def get_params(config_file, modality, modality_params, instance=None):
    """Load and update parameters for a given neurofeedback (NF) modality.

    Parameters
    ----------
    config_file : None | str | path-like
            ``None`` starts from MNE-RT's defaults, shown on each modality's
            class page (:ref:`modalities <modalities>`). A YAML file's ``NF_modality`` entries
            replace the defaults of the modalities it lists.

            .. deprecated:: 1.4
               ``config_file`` will be removed in 1.6; pass
               ``modality_params`` instead.
    modality : str
            Name of the neurofeedback modality. An instanced name
            (``"source_connectivity@theta"``, see :mod:`mne_rt._naming`) is
            accepted and split, so its base selects the config entry.
    modality_params : dict | None
            Optional parameter overrides, in either of two forms:

            * **nested** — ``{modality_name: {param: value}}``, the form
              :meth:`~mne_rt.RTStream.record_main` passes when several
              modalities run together.  Only the entries matching this
              modality are applied; entries for other modalities are ignored.
              Keys may be base modalities or instanced names; a base entry
              acts as a default for every instance of it, and an instance
              entry takes precedence.
            * **flat** — ``{param: value}``, applied directly to ``modality``.

            The two are told apart by checking whether any top-level key names
            a modality, or an instance of one.
    instance : str | None
            Full instanced name whose overrides should be applied on top of
            the base entry's.  Defaults to ``modality`` itself.  Passing it
            explicitly lets a caller that has already parsed the name avoid a
            second split.

    Returns
    -------
    params : dict
            Dictionary containing updated parameters for the specified modality.

    Raises
    ------
    ValueError
            If the modality is unknown.
    ValueError
            If ``instance`` and ``modality`` name different base modalities.
    ValueError
            If an override names a parameter this modality does not have.

    Notes
    -----
    The defaults come first, and ``modality_params`` is applied on top.

    Examples
    --------
    Three bands of one measure, sharing everything but their frequency range::

        modality_params = {
            "source_connectivity": {"method": "imcoh"},   # applies to all three
            "source_connectivity@theta": {"frange": [4, 8]},
            "source_connectivity@alpha": {"frange": [8, 13]},
            "source_connectivity@beta": {"frange": [13, 30]},
        }
    """
    if config_file is not None:
        warn(
            "`config_file` is deprecated and will be removed in 1.6; pass the "
            "parameters to change as `modality_params` instead.",
            FutureWarning,
            stacklevel=2,
        )
    return _get_params(config_file, modality, modality_params, instance)


def _get_params(config_file, modality, modality_params, instance=None):
    """:func:`get_params` without the deprecation warning, for record_main."""
    from mne_rt._modality import modality_defaults

    config = modality_defaults()
    if config_file is not None:
        import yaml

        with open(config_file, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
        entries = loaded.get("NF_modality") if isinstance(loaded, dict) else None
        if not isinstance(entries, dict):
            raise ValueError(
                f"{config_file} has no `NF_modality` section of modality entries; "
                "pass the parameters to change as `modality_params` instead."
            )
        # What an entry leaves out was unset, and derived from what it gives: its
        # ROIs from the deprecated label keys, its pairs from its ROIs. Never the
        # defaults, which would run on regions nobody chose.
        unset = {
            "source_power": ("rois",),
            "source_connectivity": ("rois", "pairs"),
            "source_graph": ("rois", "pair"),
        }
        for name, entry in entries.items():
            if isinstance(entry, dict):
                entries[name] = entry = _renamed(split_modality(name)[0], entry)
                for key in unset.get(name, ()):
                    entry.setdefault(key, None)
        config.update(entries)

    known = set(config)
    base, _ = split_modality(modality)
    if instance is None:
        instance = modality
    elif split_modality(instance)[0] != base:
        raise ValueError(
            f"`instance` {instance!r} is not an instance of modality {modality!r}; "
            "they must share a base modality."
        )

    if base not in known:
        named = f" (from {instance!r})" if instance != base else ""
        raise ValueError(f"Unknown modality {base!r}{named}, must be one of {list(config)}")

    def _merge(params, overrides, named_as):
        overrides = _renamed(base, overrides)
        unknown = set(overrides) - set(params)
        if unknown:
            raise ValueError(
                f"Unknown parameter(s) {sorted(unknown)} for modality {named_as!r}. "
                f"Available: {sorted(params)}"
            )
        for key, value in overrides.items():
            # Only dict-valued parameters merge; scalars and lists are replaced.
            # Copied: an instance's entry must not change the base's dict, nor the caller's.
            # An estimate's options go with its method: replaced whole.
            if isinstance(params[key], dict) and isinstance(value, dict) and key not in _WHOLE:
                params[key].update(_containers_copied(value))
            else:
                params[key] = _containers_copied(value)

    params = deepcopy(config[base])
    if modality_params:
        # Nested {modality: {...}} or flat {param: ...}?  A key naming any known
        # modality — or an instance of one — means the caller used the nested form.
        nested = any(
            key in known or split_modality(key)[0] in known for key in map(str, modality_params)
        )
        if nested:
            # The base entry is the default for every instance of it; the
            # instance's own entry is layered on top and wins.
            _merge(params, modality_params.get(base) or {}, base)
            if instance != base:
                _merge(params, modality_params.get(instance) or {}, instance)
        else:
            _merge(params, modality_params, instance)
    legacy = [k for k in ("brain_label", "brain_label_1", "brain_label_2") if k in params]
    if legacy and params.get("rois"):
        # An old config file's labels, which rois have always replaced.
        warn(
            f"{instance}: {legacy} are deprecated and ignored, as 'rois' is set.",
            DeprecationWarning,
            stacklevel=3,
        )
        params = {k: v for k, v in params.items() if k not in legacy}
    if base == "source_graph" and "pairs" in params and params.get("pair"):
        # An old config file's pairs, which pair has always replaced.
        warn(
            f"{instance}: 'pairs' is deprecated and ignored, as 'pair' is set.",
            DeprecationWarning,
            stacklevel=3,
        )
        params = {k: v for k, v in params.items() if k != "pairs"}
    return params


# The metrics ``spectral_connectivity_time`` lacks, as ones it has; the bool
# says whether to take the imaginary part after.
