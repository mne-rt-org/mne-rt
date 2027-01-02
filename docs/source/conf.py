import importlib.util
import json
import os
import re
import sys
import warnings
from html import escape
from unittest.mock import MagicMock

# Third-party warnings with nothing to act on:
# 1. numpydoc uses Sphinx's deprecated Options dict interface (Sphinx 9).
warnings.filterwarnings(
    "ignore",
    message=".*mapping interface for autodoc options.*",
)
try:
    from sphinx.deprecation import RemovedInSphinx11Warning
    warnings.filterwarnings("ignore", category=RemovedInSphinx11Warning)
except Exception:
    pass

# 2. numpydoc UserWarnings about custom sections in existing docstrings
#    (OperantProtocol) — cosmetic, not a build failure.
warnings.filterwarnings(
    "ignore",
    message=".*Unknown section.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=".*potentially wrong underline length.*",
    category=UserWarning,
)

# Force a non-Qt matplotlib backend BEFORE any ant/pyqtgraph import so that
# matplotlib does not try to version-check the mocked Qt modules.
os.environ.setdefault("MPLBACKEND", "Agg")

# Insert the package source so autodoc can import ant regardless of CWD
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..', '..', 'src'))

# Mock heavy GUI / hardware dependencies so autodoc works without them.
# These are installed into sys.modules HERE (at conf.py load time) so that
# autosummary's module-import phase finds them before autodoc's own mocking.
_MOCK_MODULES = [
    "qtpy",
    "qtpy.QtCore",
    "qtpy.QtGui",
    "qtpy.QtWidgets",
    "pyqtgraph",
    "pyqtgraph.Qt",
    "pyqtgraph.exporters",
    "pyvista",
    "pyvistaqt",
    "pylsl",          # not installed standalone; mne_lsl bundles its own bindings
    "pactools",
    "pyunlocbox",
    "python_osc",
    "python_osc.udp_client",
    "python_osc.dispatcher",
    "python_osc.osc_server",
    "mne_icalabel",
    # matplotlib Qt backends (topo_plot.py imports FigureCanvasQTAgg directly)
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_qt5agg",
    "matplotlib.backends.qt_compat",
]
# The artifact tutorials run pyriemann's potato: mock it only where it is absent,
# and require it when the gallery runs, rather than plot what mocks return.
if importlib.util.find_spec("pyriemann") is None:
    if os.environ.get("MNE_RT_PLOT_GALLERY", "1").lower() not in ("0", "false", "no", "off"):
        raise RuntimeError("Running the gallery needs pyriemann: pip install -e '.[docs]'")
    _MOCK_MODULES += ["pyriemann", "pyriemann.clustering", "pyriemann.estimation"]
for _mod in _MOCK_MODULES:
    sys.modules.setdefault(_mod, MagicMock())

# A real class, not a MagicMock: autodoc renders subclasses of a mocked
# QMainWindow as "alias of <MagicMock>" and drops their docstrings.
class _MockQMainWindow:
    """Placeholder used during Sphinx docs build for qtpy.QtWidgets.QMainWindow."""
    def __init__(self, *args, **kwargs): pass

sys.modules["qtpy.QtWidgets"].QMainWindow = _MockQMainWindow


# The viewers' signals are class attributes: autodoc shows their value, which a
# mock would print as "<MagicMock name='mock.Signal()' ...>".
class _MockSignal:
    """Placeholder for qtpy.QtCore.Signal during the docs build."""

    def __init__(self, *types):
        self._types = types

    def __repr__(self):
        return f"Signal({', '.join(getattr(t, '__name__', repr(t)) for t in self._types)})"


sys.modules["qtpy.QtCore"].Signal = _MockSignal
# BrainPlot.plotter's return type, which a mock would print the same way.
sys.modules["pyvistaqt"].BackgroundPlotter = type(
    "BackgroundPlotter", (), {"__module__": "pyvistaqt"}
)

# Also tell autodoc to mock them (belt-and-suspenders)
autodoc_mock_imports = _MOCK_MODULES

# Project information

project = 'MNE-RT'
copyright = '2024-2027, Payam S. Shabestari'
author = 'Payam S. Shabestari'
release = '1.4.0'

# General configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "numpydoc",
    "sphinx_gallery.gen_gallery",
    "sphinxcontrib.bibtex",
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

suppress_warnings = [
    "ref.python",            # unresolved Python cross-refs
    "app.add_node",          # sphinx-tabs node duplication
    "autosummary",           # autosummary miscellaneous
    "autoapi.python_import_resolution",
]

# autodoc / autosummary
autosummary_generate = True
autosummary_generate_overwrite = False   # keep hand-written RSTs intact
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}
autodoc_member_order = "bysource"
# A class's members inherited from a public MNE-RT base are its own API
# (Modality's fork and timed, FeatureCombiner's contributions, BrainPlot's
# methods on EvokedBrainPlot), and so are RTStream's from its private mixins.
# Not on by default, or the viewers would list every QWidget method; the
# template stops at Qt's classes. Not in autodoc_default_options either: a
# default there overrides the directive's.
def _with_inherited():
    import importlib

    from mne_rt._modality import _REGISTRY

    classes = [*_REGISTRY.values()]
    for name in ("mne_rt", "mne_rt.viz", "mne_rt.combiners", "mne_rt.protocols",
                 "mne_rt.preprocessing"):
        module = importlib.import_module(name)
        classes += [getattr(module, n) for n in getattr(module, "__all__", ())]
    public_base = lambda b: b.__module__.startswith("mne_rt") and not b.__name__.startswith("_")  # noqa: E731
    return ["RTStream", *sorted({
        c.__name__ for c in classes
        if isinstance(c, type) and any(public_base(b) for b in c.__mro__[1:])
    })]


autosummary_context = {
    "with_inherited": _with_inherited(),
    # Qt's classes (the real ones, or the build's stand-ins): not MNE-RT's API.
    "inherited_stop": "object, QObject, QWidget, QMainWindow, _MockQMainWindow",
}

# numpydoc
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False
numpydoc_xref_param_type = True       # makes types clickable cross-references
numpydoc_xref_ignore = {"optional", "default", "or"}

# HTML output

html_theme = "pydata_sphinx_theme"
html_title = "MNE-RT"
html_static_path = ['_static']
html_css_files = ['custom.css']

# The version this build is published as: "dev" (main) or "X.Y" (a release,
# also published as stable/). The docs workflow sets it; the version switcher
# marks it, and every version reads the site's one versions.json, so older
# versions list the newer ones.
docs_version = os.environ.get("MNE_RT_DOCS_VERSION", "dev")
# The theme's version banner compares `release` with versions.json's preferred
# "version": X.Y on a release's docs (stable says nothing, an older X.Y says it
# is old), and "dev" in it on main's (it says it is a development version).
release = docs_version if docs_version != "dev" else f"{release}.dev0"

html_theme_options = {
    "logo": {
        "image_light": "_static/mne_rt_logo.png",
        "image_dark":  "_static/mne_rt_logo_dark.png",
    },
    "github_url": "https://github.com/mne-rt-org/mne-rt",
    "switcher": {
        # MNE_RT_DOCS_SWITCHER_URL: another list, e.g. to preview the site locally.
        "json_url": os.environ.get(
            "MNE_RT_DOCS_SWITCHER_URL", "https://mne-rt-org.github.io/mne-rt/versions.json"
        ),
        "version_match": docs_version,
    },
    # Not fetched at build time: a pull request's build runs before the site has it.
    "check_switcher": False,
    # dev and older versions say so, and link to the stable one.
    "show_version_warning_banner": True,
    "navbar_end": ["theme-switcher", "version-switcher", "navbar-icon-links"],
    "secondary_sidebar_items": ["page-toc", "edit-this-page"],
    "show_toc_level": 2,
    "navigation_depth": 3,
    "show_nav_level": 1,
}

html_sidebars = {
    "index": [],
    "roadmap": [],
    "**": ["sidebar-nav-bs"],
}

# Intersphinx

intersphinx_mapping = {
    "python":  ("https://docs.python.org/3/", None),
    "numpy":   ("https://numpy.org/doc/stable/", None),
    "scipy":   ("https://docs.scipy.org/doc/scipy/", None),
    "mne":     ("https://mne.tools/stable/", None),
    "mne_lsl": ("https://mne.tools/mne-lsl/stable/", None),
    "mne_connectivity": ("https://mne.tools/mne-connectivity/stable/", None),
}

# Bibliography

bibtex_bibfiles = ['references.bib']
bibtex_default_style = 'unsrt'

# Sphinx Gallery

_examples_root = os.path.abspath(os.path.join(_here, '..', '..', 'examples'))
_tutorials_root = os.path.abspath(os.path.join(_here, '..', '..', 'tutorials'))

# MNE_RT_PLOT_GALLERY=0 builds the pages without running the examples (pull
# requests do); a bool here, as `-D plot_gallery=0` arrives as a string.
plot_gallery = os.environ.get("MNE_RT_PLOT_GALLERY", "1").lower() not in ("0", "false", "no", "off")

# One folder per category, in this order; a new category is added here too.
_example_categories = ['neurofeedback', 'features', 'artifacts', 'epochs', 'decoding', 'studies']
_tutorial_categories = ['intro', 'features', 'protocols', 'artifacts', 'decoding']

sphinx_gallery_conf = {
    'examples_dirs':        [_tutorials_root, _examples_root],
    'gallery_dirs':         ['auto_tutorials', 'auto_examples'],
    'subsection_order':     [f'../../tutorials/{c}' for c in _tutorial_categories]
                            + [f'../../examples/{c}' for c in _example_categories],
    'within_subsection_order': 'FileNameSortKey',
    'remove_config_comments': True,
    'thumbnail_size':       (640, 400),  # sharp at the cards' width
    'filename_pattern':     r'(ex|\d\d)_\w+\.py$',
    'run_stale_examples':   False,   # only re-run when source md5 changes
    'plot_gallery':         plot_gallery,
    'download_all_examples': False,
    'show_memory':          False,
    # "Examples using ..." on each API page (the autosummary templates' minigallery).
    'backreferences_dir':   'generated',
    'doc_module':           ('mne_rt',),
    'reference_url':        {'mne_rt': None},
    'first_notebook_cell':  "import matplotlib\nmatplotlib.use('Agg')\n",
    'abort_on_example_error': False,
    'parallel':             True,
}


# Pages that moved, old path -> new path. Each old page sends visitors on.
_moved_pages = {
    'tutorial.html': 'auto_tutorials/intro/10_overview.html',
    'modalities.html': 'api/modalities.html',
    # Out of the API in 1.4: private helpers, reached through SessionContext.
    'generated/mne_rt.modalities.ModalityMixin.html': 'generated/mne_rt.SessionContext.html',
    # A viewer since 1.4, in mne_rt.viz.
    'generated/mne_rt.SessionMonitor.html': 'generated/mne_rt.viz.SessionMonitor.html',
    'auto_examples/getting_started/ex_first_session.html': 'auto_tutorials/intro/20_first_session.html',
}
for _category, _names in {
    'neurofeedback': ['ex_alpha_laterality_nf', 'ex_complete_nf_session', 'ex_motor_imagery_nf'],
    'artifacts': ['ex_artifact_comparison', 'ex_bad_channel_detection', 'ex_maxwell_realtime'],
    'epochs': ['ex_erp_plots'],
    'decoding': ['ex_motor_imagery_decode'],
}.items():
    for _name in _names:  # at the top of auto_examples until 1.4
        _moved_pages[f'auto_examples/{_name}.html'] = f'auto_examples/{_category}/{_name}.html'


def _modality_registry():
    from mne_rt._modality import _REGISTRY

    return _REGISTRY


# The old modalities page's section titles' ids (its contents and ¶ links), by modality.
_old_modality_titles = {
    'sensor-power': 'sensor_power', 'band-ratio': 'band_ratio', 'erd-ers': 'erd_ers',
    'laterality': 'laterality', 'laterality-erd-ers': 'laterality_erd_ers',
    'instantaneous-phase': 'instantaneous_phase', 'eeg-microstates': 'microstates',
    'slow-cortical-potentials': 'scp', 'peak-alpha-frequency': 'peak_alpha_freq',
    'hjorth-parameters': 'hjorth', 'spectral-centroid': 'spectral_centroid',
    'entropy': 'entropy', 'argmax-frequency': 'argmax_freq',
    'individual-peak-power': 'individual_peak_power',
    'cross-frequency-coupling-sensor': 'cfc_sensor', 'sensor-connectivity': 'sensor_connectivity',
    'connectivity-ratio': 'connectivity_ratio', 'sensor-graph': 'sensor_graph',
    'source-power': 'source_power', 'source-connectivity': 'source_connectivity',
    'source-graph': 'source_graph', 'decode': 'decode',
}


def _old_modality_anchors():
    page = {n: f'generated/mne_rt.modalities.{c.__name__}.html' for n, c in _modality_registry().items()}
    # Each section had a label's id (Sphinx wrote it with hyphens; the label had
    # underscores) and its title's.
    moved = {f'#modality-{k}': page[n] for n in page for k in {n, n.replace('_', '-')}}
    moved.update({f'#{title}': page[n] for title, n in _old_modality_titles.items()})
    moved['#your-own-modality'] = moved['#custom-modalities'] = 'api/modalities.html#custom-modalities'
    return moved


# The old modalities page's sections, now each modality's class page.
_moved_anchors = {'modalities.html': _old_modality_anchors()}


def _redirect_moved_pages(app, exception):
    # dirhtml and singlehtml lay their pages out differently.
    if exception is not None or app.builder.name != 'html':
        return
    for old, new in _moved_pages.items():
        path = os.path.join(app.outdir, old)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        target = os.path.relpath(new, os.path.dirname(old) or '.')
        anchors = {
            h: os.path.relpath(page, os.path.dirname(old) or '.')
            for h, page in _moved_anchors.get(old, {}).items()
        }
        with open(path, 'w') as fh:
            fh.write(
                '<!DOCTYPE html><html><head><meta charset="utf-8">'
                f'<meta http-equiv="refresh" content="0; url={target}">'
                f'<link rel="canonical" href="{target}">'
                # The script keeps a #section of the old link, or follows the section to
                # the page it moved to; the refresh is the fallback.
                f'<script>var moved = {json.dumps(anchors)};'
                f'location.replace(moved[location.hash] || "{target}" + location.search + location.hash)'
                '</script></head>'
                f'<body><a href="{target}">Moved here.</a></body></html>\n'
            )


# One line per gallery card, shown over its picture on hover; sphinx-gallery
# would show the page's whole first paragraph.
_card_hints = {
    '10_overview': 'How a stream becomes feedback, one window at a time.',
    '20_first_session': 'A neurofeedback session in five steps, on a simulated recording.',
    '30_after_the_session': 'The saved files, the report, and studies over several sessions.',
    '10_band_power': 'The power of a frequency band, the most common feedback signal.',
    '20_spectral_peak': 'Where the power sits in a band: the dominant frequency.',
    '30_time_domain': "The signal's shape over time: regularity, slow drifts and phase.",
    '40_microstates': 'EEG as a sequence of a few scalp maps.',
    '50_connectivity': 'How channels relate, rather than how strong each one is.',
    '60_source_space': 'Feedback from brain regions rather than scalp channels.',
    '10_rewarding_a_level': 'Five ways to decide whether a window earned its reward.',
    '20_adaptive_difficulty': 'Keeping the task hard enough, but not too hard.',
    '30_schedules_and_controls': 'Two bands at once, rewards on a schedule, and sham.',
    '10_bad_channels_and_windows': 'Finding channels and windows too disturbed to trust.',
    '20_eye_blinks': 'Removing blinks as they happen, with LMS or ORICA.',
    '30_bursts_asr': 'Movement, electrode pops and muscle bursts, removed with ASR.',
    '10_fit_and_validate': 'Training a decoder and checking it before a session.',
    '20_decoding_live': "A decoder's probability as the feedback, window by window.",
    'ex_alpha_laterality_nf': 'Feedback on the balance of alpha between the hemispheres.',
    'ex_complete_nf_session': 'A whole session, from baseline to the saved report.',
    'ex_motor_imagery_nf': "Feedback on the mu rhythm's drop during imagined movement.",
    'ex_artifact_comparison': 'Four correction methods side by side on one live stream.',
    'ex_bad_channel_detection': 'Flagging dead, noisy and poorly coupled channels as data arrive.',
    'ex_maxwell_realtime': 'MEG cleaned of outside interference, chunk by chunk.',
    'ex_erp_plots': 'Evoked responses built up trial by trial.',
    'ex_motor_imagery_decode': 'Imagined left and right hand movement, classified live.',
    'ex_sensor_connectivity': 'Coherence against imaginary coherence when one source reaches two channels.',
    'ex_combining_features': 'Two features, one feedback value: three combiners on the same windows.',
    'ex_evoked_sources_live': "An auditory response averaged live, and the epochs its sources need.",
    'ex_custom_modality': 'A feature of your own, here the 1/f exponent, fed back as the built-in ones are.',
    'ex_why_source_space': 'Two occipital regions that every electrode mixes, separated in source space.',
    'ex_scp_training': 'Cued negativity and positivity, each trial from its own start, with transfer trials.',
    'ex_comparing_protocols': 'A fixed against an adaptive threshold, the order counterbalanced across sessions.',
    'ex_sham_controlled_study': 'Real against sham feedback over two sessions, saved in BIDS and analysed offline.',
    '40_measure_latency': 'How long a sample takes to become feedback on your own machine.',
}
_thumb_re = re.compile(r'sphx_glr_(\w+?)_thumb\.')
_tooltip_re = re.compile(r'tooltip="[^"]*"')


def _short_card_hints(app, doctree):
    # Every tile, on the gallery indexes and in the API pages' "Examples using"
    # minigalleries: a tile is a raw <div tooltip="..."> and, after it, its image.
    from docutils import nodes

    tile = None
    for node in doctree.findall(lambda n: isinstance(n, (nodes.raw, nodes.image))):
        if isinstance(node, nodes.raw):
            if 'sphx-glr-thumbcontainer' in node.astext() and 'tooltip=' in node.astext():
                tile = node
            continue
        match = _thumb_re.search(node.get('uri', ''))
        text = _card_hints.get(match.group(1)) if match and tile is not None else None
        if text:
            html = _tooltip_re.sub(f'tooltip="{escape(text, quote=True)}"', tile.astext(), count=1)
            tile.replace(tile.children[0], nodes.Text(html))
        tile = None


# Qt's event handlers, overridden by the viewers: Qt calls them, users don't.
# A hook, not exclude-members: autosummary's Methods tables call it too.
_QT_HANDLERS = {
    "changeEvent", "closeEvent", "eventFilter", "keyPressEvent",
    "mouseClickEvent", "resizeEvent", "showEvent",
}


def _skip_qt_handlers(app, what, name, obj, skip, options):
    if name in _QT_HANDLERS:
        return True
    return None


def _public_bases(app, name, obj, options, bases):
    # Private mixins (RTStream's saving and report, the protocols' rollback): not API.
    public = [
        b
        for b in bases
        if not (b.__name__.startswith("_") and b.__module__.startswith("mne_rt."))
    ]
    bases[:] = public or [object]  # as for a class with no base of its own


def setup(app):
    app.connect('autodoc-process-bases', _public_bases)
    app.connect('autodoc-skip-member', _skip_qt_handlers)
    app.connect('doctree-read', _short_card_hints)
    app.connect('build-finished', _redirect_moved_pages)
