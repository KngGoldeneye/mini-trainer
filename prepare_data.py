"""
Build the training corpus (~37 MB, de-duplicated, about half code and half prose)
from pinned, permissively licensed sources, in one command:

  python prepare_data.py --download

That fetches anything missing into a source cache (default .cache/sources, or
--sources DIR / MINI_GPT_SOURCES), then writes train.txt, val.txt and
manifest.json to data/ (or --data_dir / MINI_GPT_DATA_DIR). Later runs without
--download reuse the cache. Every source is pinned to an exact git commit or
PyPI release (with its SHA-256), so builds are reproducible.

  Code : CPython 3.14.0 standard library (PSF), TheAlgorithms/Python (MIT), and
         39 well-documented MIT/BSD libraries (Django, SQLAlchemy, SymPy, Flask,
         Click, pytest, mypy, Sphinx, Twisted, ...), each capped so none dominates.
  Prose: CPython documentation (PSF), every PEP (public domain / CC0), and the
         documentation shipped with those libraries.

reStructuredText and Markdown markup are stripped so only clean paragraphs,
headings and lists remain; code blocks are dropped from prose. Licence headers
are stripped from code. Documents are de-duplicated (whole files, and repeated
prose paragraphs). Validation uses whole held-out documents, so val loss
measures generalisation, not memorisation.

  python prepare_data.py --notices    # regenerate THIRD_PARTY_NOTICES.md from the sources
"""
import argparse, glob, hashlib, json, os, random, re, shutil, subprocess, tarfile, textwrap
import urllib.request, zipfile

SEP = "\n\n\n"  # document separator: two blank lines
RNG = random.Random(42)

# ---------------------------------------------------------------- pinned sources
GIT_SOURCES = {
    # name: (repository, ref, sparse-checkout patterns or None, licence)
    "cpython": ("https://github.com/python/cpython", "refs/tags/v3.14.0", ["/Lib/", "/Doc/", "/LICENSE"], "PSF-2.0"),
    "peps": ("https://github.com/python/peps", "4a98ef2d6cccc1d5c610166e5afba145f3690b0c", ["/peps/"],
             "public domain / CC0-1.0"),
    "algos": ("https://github.com/TheAlgorithms/Python", "30507bbe41397065728167fb09aa820f9fce8dc7", None, "MIT"),
}
PYPI_SOURCES = [
    # (name, version, licence, sdist url, sha256)
    ("flask", "3.1.3", "BSD-3-Clause", "https://files.pythonhosted.org/packages/26/00/35d85dcce6c57fdc871f3867d465d780f302a175ea360f62533f12b27e2b/flask-3.1.3.tar.gz",
     "0ef0e52b8a9cd932855379197dd8f94047b359ca0a78695144304cb45f87c9eb"),
    ("click", "8.5.1", "BSD-3-Clause", "https://files.pythonhosted.org/packages/45/37/edbf1b0707709013c0cf2e8317e03d97ed29bf4cac709fe328904ae92a38/click-8.5.1.tar.gz",
     "9bbfada76703fd1d784b83eea012e3e8c6a001a876543ef104fa56aaaeb072b4"),
    ("jinja2", "3.1.6", "BSD-3-Clause", "https://files.pythonhosted.org/packages/df/bf/f7da0350254c0ed7c72f3e33cef02e048281fec7ecec5f032d4aac52226b/jinja2-3.1.6.tar.gz",
     "0137fb05990d35f1275a587e9aee6d56da821fc83491a0fb838183be43f66d6d"),
    ("werkzeug", "3.1.9", "BSD-3-Clause", "https://files.pythonhosted.org/packages/a4/34/4dd12fc8bb7d61c91467ec3efe415ffa7d5456f799954b40c5bbaeae470e/werkzeug-3.1.9.tar.gz",
     "55ca7c70a75689be937aa27f8ff4b018f06ff4838fc73045560bf0f5a1291060"),
    ("itsdangerous", "2.2.0", "BSD-3-Clause", "https://files.pythonhosted.org/packages/9c/cb/8ac0172223afbccb63986cc25049b154ecfb5e85932587206f42317be31d/itsdangerous-2.2.0.tar.gz",
     "e0050c0b7da1eea53ffaf149c0cfbb5c6e2e2b69c4bef22c81fa6eb73e5f6173"),
    ("django", "6.1.3", "BSD-3-Clause", "https://files.pythonhosted.org/packages/55/79/49a609ea76ec51404b482932e33f1e6858946b920232c11b11a25bea3032/django-6.1.3.tar.gz",
     "b5d2d9e35295065d13b1927b3f19a59bd119f737aa6299def14ccca1ae3c8c0d"),
    ("sqlalchemy", "2.1.9", "MIT", "https://files.pythonhosted.org/packages/3f/69/b87a540f6888ebc1f63a6e6138e8dc0827331a9be7c5eb15e3bd40a76281/sqlalchemy-2.1.9.tar.gz",
     "d700a8b2edfb26282a470333d6bc4a454c4acda4d201a3bea7b72fa76c217d28"),
    ("sympy", "1.14.0", "BSD-3-Clause", "https://files.pythonhosted.org/packages/83/d3/803453b36afefb7c2bb238361cd4ae6125a569b4db67cd9e79846ba2d68c/sympy-1.14.0.tar.gz",
     "d3d3fe8df1e5a0b42f0e7bdf50541697dbe7d23746e894990c030e2b05e72517"),
    ("networkx", "3.7", "BSD-3-Clause", "https://files.pythonhosted.org/packages/dc/76/3af777226b63a5e64a6b36b1ec5855c14e2b94a37096d4760e595fc43511/networkx-3.7.tar.gz",
     "fd77a511bd90f39f3d016351345b52cf5319b813bdca01de3f755d3cca62e96a"),
    ("attrs", "26.1.0", "MIT", "https://files.pythonhosted.org/packages/9a/8e/82a0fe20a541c03148528be8cac2408564a6c9a0cc7e9171802bc1d26985/attrs-26.1.0.tar.gz",
     "d03ceb89cb322a8fd706d4fb91940737b6642aa36998fe130a9bc96c985eff32"),
    ("pydantic", "2.14.4", "MIT", "https://files.pythonhosted.org/packages/8e/25/3ec212432a6031b65f043eaca9c820ddf87c0d0aa330023e64f79fcb5db6/pydantic-2.14.4.tar.gz",
     "7c19f1d46f8accf55a4617a6116e1ade64840870f397b846a2c53fb9019414ba"),
    ("rich", "15.0.0", "MIT", "https://files.pythonhosted.org/packages/c0/8f/0722ca900cc807c13a6a0c696dacf35430f72e0ec571c4275d2371fca3e9/rich-15.0.0.tar.gz",
     "edd07a4824c6b40189fb7ac9bc4c52536e9780fbbfbddf6f1e2502c31b068c36"),
    ("typer", "0.29.3", "MIT", "https://files.pythonhosted.org/packages/f4/8f/4583099c74623e04610d9df01ff58a9217935e88fdbd4b14167ebe99c134/typer-0.29.3.tar.gz",
     "8189a53bb9684dc551e0b61e71904b323214884f2eb14bfe71aa859ae980d10a"),
    ("more-itertools", "11.2.1", "MIT", "https://files.pythonhosted.org/packages/52/b8/c63995bebbb9ac9c059350e0fb8c82c2420c85aeca7d34e40aecf3df9281/more_itertools-11.2.1.tar.gz",
     "cbf08fd0af284dc69718b9b76a8e6203df624d70209ea511e4219d350c856f63"),
    ("pyparsing", "3.3.3", "MIT", "https://files.pythonhosted.org/packages/e4/11/b213bebff182584360cb8d17c72c1677fec5c5c228de439e63bcf8ab1c8f/pyparsing-3.3.3.tar.gz",
     "928ae7e20211f3b6f3915a72f06a0cfd29ab9d24279dd6346b6b1a7146397d36"),
    ("black", "26.10.1", "MIT", "https://files.pythonhosted.org/packages/f8/65/a9611a6ec0a8c88d86e59385da02d68d9533f7e86a05913d20c67be54029/black-26.10.1.tar.gz",
     "5f9f83beae62437e060dafd53d7f1fc327e3d3494f74d72ee5c2b73eb90fc4e7"),
    ("isort", "9.0.2", "MIT", "https://files.pythonhosted.org/packages/da/cf/068066b8fdab91cd40bcd63e483137908710a3d25a4d3a01b538be45d9d6/isort-9.0.2.tar.gz",
     "d2298980ce44350f11d9d24c8150eaef1883431ec203dddbb4e9b5c3ceb54c70"),
    ("pytest", "9.2.0", "MIT", "https://files.pythonhosted.org/packages/79/42/bb4641652e58dedeac2ec51abc1f8cae4fee4ec63899a0999016229a0f2a/pytest-9.2.0.tar.gz",
     "97c4f3b1f3c7414aa36465e09b8220f1d03627993bd51b1282e193753c80557b"),
    ("pluggy", "1.7.0", "MIT", "https://files.pythonhosted.org/packages/bf/db/7fc19e6f2dc92a966727031389fc2e08b558f0f25eb7403c1119ad4713cd/pluggy-1.7.0.tar.gz",
     "d1eaa46ebb595891b860ab086b4d09c8588af65ebd4361b8e8f4bb8920b90ba8"),
    ("urllib3", "2.8.0", "MIT", "https://files.pythonhosted.org/packages/e3/05/b17359e1cefb4f909b5e40b1b90a496d987258916dbbf88e842c729f510e/urllib3-2.8.0.tar.gz",
     "63bf2ead4c879426ebf22ef2a781eeb4aa3b4ae798a0435506f8687fd5bb9b63"),
    ("sphinx", "9.2.0", "BSD-2-Clause", "https://files.pythonhosted.org/packages/64/d4/413466f0be8b1cb0e3e43893a148b96d7462d0923d82b4166b21afc5f30c/sphinx-9.2.0.tar.gz",
     "90470459f3cab15d9dfed146c71cf77694b0445df17b2e0e69059cb9f7fc9ee4"),
    ("pygments", "2.21.0", "BSD-2-Clause", "https://files.pythonhosted.org/packages/49/2e/ced460408999b33da6b31b0021b0f37d329e202d4169aeb164493778f25b/pygments-2.21.0.tar.gz",
     "610ca751c9bc2492b38eb9a38a7fbc93edbbb2d7182edaf34e66ae493dee5c8c"),
    ("httpx", "0.29.0", "BSD-3-Clause", "https://files.pythonhosted.org/packages/9a/d5/b4d2c4d397b7c0222635cd069098f232fb5cba31f6749e77b339e263b52c/httpx-0.29.0.tar.gz",
     "700928ee6c1f4213795e67c47eba8f8553639069fea89199f71d654e38edc593"),
    ("starlette", "1.10.0", "BSD-3-Clause", "https://files.pythonhosted.org/packages/48/bb/3d8757f21e9a53d9035c9eb039a777047139a16bfdbedfc7a58241c3d914/starlette-1.10.0.tar.gz",
     "b8399098d4c1e3522734f7235dc79b1fc967f96cf139c81e0fa30479e0685f9b"),
    ("marshmallow", "4.4.0", "MIT", "https://files.pythonhosted.org/packages/0d/3e/2b75ae631789fc13191ab82bc08957af381c00fffc5fefc6248b719bc9d2/marshmallow-4.4.0.tar.gz",
     "9e6ffa8511012ca89732324c1c253efd7b4d35632dcbdf80aa793fe01804af3e"),
    ("mypy", "2.4.1", "MIT", "https://files.pythonhosted.org/packages/4a/3c/78ecece71ee4b5445389a4ccd11627cfb9c69e4de554d11060171f376305/mypy-2.4.1.tar.gz",
     "63b590965691e540a335fa74dadf31a7069142f6b72e234689bbd244edf55623"),
    ("jedi", "0.20.1", "MIT", "https://files.pythonhosted.org/packages/a3/a4/4692ecd7fa700ac1066b1c1f6cadef60aa2e01e5e364710235137d823e0a/jedi-0.20.1.tar.gz",
     "2f71208c3f9c1bca057c0e90d3f272aba44ace88fc4067d7587e9e069331b7e5"),
    ("parso", "0.8.7", "MIT", "https://files.pythonhosted.org/packages/30/4b/90c937815137d43ce71ba043cd3566221e9df6b9c805f24b5d138c9d40a7/parso-0.8.7.tar.gz",
     "eaaac4c9fdd5e9e8852dc778d2d7405897ec510f2a298071453e5e3a07914bb1"),
    ("prompt_toolkit", "3.0.53", "BSD-3-Clause", "https://files.pythonhosted.org/packages/7d/ea/39b988c938f75cb75d7045b5c69f8bfed47ee2152c8837fb403de29d6fb8/prompt_toolkit-3.0.53.tar.gz",
     "9ec8a0ad96d5c56148b3f914aa79c1564c3fde5d2e6b876e7bc327e353cf8fa6"),
    ("ipython", "9.19.1", "BSD-3-Clause", "https://files.pythonhosted.org/packages/00/7e/26321a87b91702b94b62a8d90acdbff90d7d928e0216457c24a30dc25b86/ipython-9.19.1.tar.gz",
     "8d717edbe293adcb1b9fdeaad7ccfb1573f62d91bc10f0ae62604dbf31e6acac"),
    ("traitlets", "5.16.1", "BSD-3-Clause", "https://files.pythonhosted.org/packages/2c/2e/a7fbfe268c8a3b32546930c0297c101d65a4a14c304ad5790a9f478f0e4e/traitlets-5.16.1.tar.gz",
     "ed900c2b631aa3a112811139fa97b8d2c3bad5e989656bba4b7e52c7852c18c1"),
    ("toolz", "1.2.0", "BSD-3-Clause", "https://files.pythonhosted.org/packages/31/6f/ae20c212a07aa2d156c787383d8088a5e045ee39628661edb190c97e1659/toolz-1.2.0.tar.gz",
     "9667a038e9d6ecba37995e26cb2f59ec6420b6ad8dd9677de59db9b956b08490"),
    ("boltons", "26.2.0", "BSD-3-Clause", "https://files.pythonhosted.org/packages/71/56/14c4a4931910a81ddeccfbe227925ea738e3c445d3e2af960f0bcbba1616/boltons-26.2.0.tar.gz",
     "d39cfd15c1a1c3bd4d705c82252fa9edb8e4f5e8cc039f8e39afac7b1b47e92c"),
    ("markdown", "3.11.4", "BSD-3-Clause", "https://files.pythonhosted.org/packages/1c/ff/8644daa33bfdf552c9cfec8d1fc2c690f57a347808f62c406ac6557329c2/markdown-3.11.4.tar.gz",
     "c911a757f33d64a2578bed2d20c57e007b2aedd8a67bceabd593b31143d54ead"),
    ("mistune", "3.4.0", "BSD-3-Clause", "https://files.pythonhosted.org/packages/96/eb/749a4e69bf7396e751ae37444abe997eff2254e695a8095b84d1c89c1181/mistune-3.4.0.tar.gz",
     "2eaf7952af928ca8d33b779762effc1da517b62c6ad85ec8ca957e3b07b9782a"),
    ("joblib", "1.6.0", "BSD-3-Clause", "https://files.pythonhosted.org/packages/d5/1d/537ab090f302b838943a1b56497dd53059b9a9b46a074936470173a2e207/joblib-1.6.0.tar.gz",
     "2ccc96785b12046c08fd6d55839c12857831b54a3c1673ffadd2f04bfc4eda03"),
    ("sqlparse", "0.6.1", "BSD-3-Clause", "https://files.pythonhosted.org/packages/7e/e0/361c764ea58cc1a75f7b4b424a74b08449db8bfa5e9199c7275999fdd1b9/sqlparse-0.6.1.tar.gz",
     "ca722573f848ff2d30e40ea30f53a104b7dea7635ea9285891263eb2c58fb6e7"),
    ("pyyaml", "6.0.4", "MIT", "https://files.pythonhosted.org/packages/76/b8/c0b780928e2fb1c87e9e375818c6f121da2398b071012d1747be300b83f4/pyyaml-6.0.4.tar.gz",
     "e24bf71af8a432d7808fabff134d38dfe16d3cbb41f2873bb4b1e42422de0a1a"),
    ("twisted", "26.10.0", "MIT", "https://files.pythonhosted.org/packages/fe/31/a5f99ae7f1550914b0702b8f78118d95a79da20525d26fbc1b2ab42bc8ae/twisted-26.10.0.tar.gz",
     "5f0355403e507fc23ceea85e9dbb4bc59335aabde41dd324e8b8cea180dd38de"),
]

# Character budgets after cleaning and de-duplication (~37 MB in total).
TARGETS = {
    "code: standard library": 8_000_000,
    "code: TheAlgorithms": 2_500_000,
    "code: libraries": 8_000_000,
    "prose: Python documentation": 6_500_000,
    "prose: library documentation": 7_000_000,
    "prose: PEPs": 5_000_000,
}
PER_LIBRARY_CODE = 900_000      # cap per library, so e.g. SymPy can't crowd out the rest
PER_LIBRARY_DOCS = 2_000_000
VAL_FRACTION = 0.02

SKIP_CODE_DIRS = {"web_programming", "scripts", ".github", "docs", "file_transfer"}
SKIP_STDLIB = {"test", "tests", "idlelib", "lib2to3", "site-packages", "dist-packages", "encodings",
               "pydoc_data", "ensurepip", "__pycache__", "tkinter", "turtledemo", "_pyrepl", "__phello__"}
SKIP_LIB_PARTS = {"test", "tests", "testing", "testsuite", "docs", "doc", "examples", "example", "benchmarks",
                  "bench", "scripts", "tools", "ci", ".github", "build", "vendor", "_vendor", "vendored",
                  "extern", "externals", "third_party", "typeshed", "locale", "migrations", "fixtures"}
SKIP_DOC_NAMES = re.compile(r"(changelog|changes|history|news|authors|licen[cs]e|contributors|"
                            r"code_of_conduct|security|copying|notice)", re.I)
SKIP_DOC_PARTS = {"releases", "changelog", "_build", "locale", "_templates", "_static", "internals"}
LICENSE_WORDS = re.compile(r"copyright|licen[cs]e|all rights reserved|author|"
                           r"(contributed|written|modified|maintained) by|@\w+\.\w+", re.I)


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- downloading
def fetch_git(cache, name):
    url, ref, paths, _ = GIT_SOURCES[name]
    dst = os.path.join(cache, name)
    stamp = os.path.join(dst, ".mini-gpt-ref")
    want = json.dumps([ref, paths])
    if os.path.exists(stamp) and open(stamp, encoding="utf-8").read() == want:
        return dst
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    git = lambda *a: subprocess.run(["git", "-C", dst, *a], check=True, capture_output=True, text=True)
    git("init", "-q")
    git("remote", "add", "origin", url)
    if paths:
        git("sparse-checkout", "set", "--no-cone", *paths)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", ref)
    git("checkout", "-q", "FETCH_HEAD")
    open(stamp, "w", encoding="utf-8").write(want)
    return dst


def fetch_pypi(cache, name, version, url, sha256):
    dst = os.path.join(cache, "pypi", f"{name}-{version}")
    if os.path.exists(os.path.join(dst, ".mini-gpt-ok")):
        return dst
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    data = urllib.request.urlopen(url, timeout=300).read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise SystemExit(f"{name} {version}: SHA-256 mismatch (expected {sha256}, got {got})")
    arc = os.path.join(dst, os.path.basename(url))
    open(arc, "wb").write(data)
    if arc.endswith(".zip"):
        with zipfile.ZipFile(arc) as z:
            z.extractall(dst)                     # zipfile strips absolute and ../ paths
    else:
        with tarfile.open(arc) as t:
            t.extractall(dst, filter="data")      # refuses links and paths outside dst
    os.remove(arc)
    open(os.path.join(dst, ".mini-gpt-ok"), "w", encoding="utf-8").write(sha256)
    return dst


def download_all(cache):
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(cache, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        jobs = [pool.submit(fetch_git, cache, n) for n in GIT_SOURCES]
        jobs += [pool.submit(fetch_pypi, cache, n, v, u, h) for n, v, _, u, h in PYPI_SOURCES]
        for j in jobs:
            j.result()


def source_paths(cache):
    git = {n: os.path.join(cache, n) for n in GIT_SOURCES}
    libs = {n: os.path.join(cache, "pypi", f"{n}-{v}") for n, v, *_ in PYPI_SOURCES}
    missing = [p for p in [*git.values(), *libs.values()] if not os.path.isdir(p)]
    if missing:
        raise SystemExit(f"{len(missing)} sources missing from {cache} (e.g. {missing[0]}); "
                         f"run with --download")
    return git, libs


# ---------------------------------------------------------------- code
def strip_license_header(src):
    """Drop copyright / licence / credit comment blocks from the module header
    (everything before the first top-level def or class)."""
    lines = src.splitlines()
    if lines and lines[0].startswith("#!"):
        lines = lines[1:]
    header_end = next((k for k, l in enumerate(lines) if re.match(r"(def|class|async def) ", l)), len(lines))
    out, k = [], 0
    while k < len(lines):
        if k < header_end and lines[k].startswith("#"):
            j = k
            while j < len(lines) and lines[j].startswith("#"):
                j += 1
            if not LICENSE_WORDS.search("\n".join(lines[k:j])):
                out.extend(lines[k:j])
            k = j
        else:
            out.append(lines[k]); k += 1
    return "\n".join(out)


def clean_code(src):
    src = strip_license_header(src.replace("\t", "    "))
    src = re.sub(r"^__(author|copyright|credits|license|email|maintainer)__\s*=.*\n", "", src, flags=re.M)
    out = "\n".join(l.rstrip() for l in src.splitlines())
    out = re.sub(r'\nif __name__ == "__main__":\n(    .*\n?|\n)*', "\n", out)  # doctest runner boilerplate
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out


def fingerprint(text):
    return hash(re.sub(r"\s+", " ", text).strip().lower())


def dedup_docs(docs):
    """Drop documents whose whitespace-normalised text was already seen."""
    seen, out = set(), []
    for d in docs:
        h = fingerprint(d)
        if h not in seen:
            seen.add(h); out.append(d)
    return out


SEEN_PARAS = set()


def dedup_paragraphs(doc):
    """Drop prose paragraphs that already appeared in an earlier document (boilerplate)."""
    keep = []
    for p in doc.split("\n\n"):
        if len(p) > 60:
            h = fingerprint(p)
            if h in SEEN_PARAS:
                continue
            SEEN_PARAS.add(h)
        keep.append(p)
    while keep and len(keep[-1]) < 80:
        keep.pop()
    return "\n\n".join(keep)


# ---------------------------------------------------------------- reStructuredText -> plain prose
CODE_DIRECTIVES = {"code-block", "code", "sourcecode", "doctest", "testcode", "testoutput",
                   "testsetup", "testcleanup", "productionlist", "literalinclude", "highlight",
                   "csv-table", "list-table", "table", "toctree", "image", "figure", "raw",
                   "include", "index", "only", "math", "graphviz", "rubric", "contents",
                   "sectionauthor", "moduleauthor", "module", "currentmodule", "seealso",
                   "audit-event", "impl-detail", "availability", "tabularcolumns", "data",
                   "opcode", "envvar", "option", "cmdoption", "pdbcommand", "2to3fixer",
                   "c:function", "c:type", "c:macro", "c:member", "c:var", "c:struct"}
SIGNATURE_DIRECTIVES = {"function", "method", "class", "exception", "classmethod",
                        "staticmethod", "decorator", "coroutinefunction", "coroutinemethod",
                        "abstractmethod", "attribute", "property"}


def inline(text):
    text = re.sub(r"`([^`<]+?)\s*<[^>]+>`_+", r"\1", text)          # `text <url>`_
    text = re.sub(r":[\w:.-]+:`!?~?([^`<]+?)(?:\s*<[^>]+>)?`", r"\1", text)  # :role:`x` / :role:`text <target>`
    text = re.sub(r"`+([^`]+)`+_*", r"\1", text)                     # ``x`` / `x`_
    text = re.sub(r"\[\d+\]_|\[#\w*\]_|\|\w+\|", "", text)           # citations, substitutions
    text = re.sub(r"\*\*([^*]+)\*\*|\*([^*\s][^*]*)\*", lambda m: m.group(1) or m.group(2), text)
    return re.sub(r"\s+", " ", text).strip()


def indent_of(lines):
    return min(len(l) - len(l.lstrip()) for l in lines if l.strip())


def clean_rst(src, is_pep=False):
    if is_pep:
        src = src.split("\n\n", 1)[-1]          # skip the RFC-822 style header block
    out = []
    skip_deeper = None                           # skip paragraphs indented deeper than this
    for p in re.split(r"\n\s*\n", src):
        lines = [l.rstrip() for l in p.splitlines() if l.strip()]
        if not lines:
            continue
        ind = indent_of(lines)
        if skip_deeper is not None:
            if ind > skip_deeper:
                continue                         # body of a code block / skipped directive
            skip_deeper = None
        first = lines[0].strip()

        # directives:  .. name:: args
        m = re.match(r"\.\.\s+([\w:-]+)::\s*(.*)", first)
        if m:
            name, arg = m.group(1), m.group(2)
            if name in SIGNATURE_DIRECTIVES and arg:
                out.append(arg)                  # e.g. "sorted(iterable, /, *, key=None, reverse=False)"
            elif name not in SIGNATURE_DIRECTIVES and name not in (
                    "note", "warning", "tip", "important", "versionadded", "versionchanged",
                    "deprecated", "admonition", "topic", "attention", "caution", "hint"):
                skip_deeper = ind
            rest = [l for l in lines[1:] if not l.strip().startswith(":")]   # drop :options:
            if rest and name not in CODE_DIRECTIVES and skip_deeper is None:
                lines, first = rest, rest[0].strip()
            else:
                continue
        elif first.startswith(".."):            # comments, link targets
            skip_deeper = ind
            continue

        dedented = [l[ind:] for l in lines]
        # section heading: text with an underline (optionally an overline)
        if set(dedented[-1].strip()) <= set("=-~^*#\"'+`") and len(dedented[-1].strip()) >= 3:
            title = [l for l in dedented if not set(l.strip()) <= set("=-~^*#\"'+`")]
            if len(title) == 1 and title[0][:1].isalnum():
                out.append(inline(title[0]))
            continue
        if any(l.lstrip().startswith((">>>", "|", "+-", "=====")) for l in dedented):
            continue                             # interactive sessions, tables
        if first.startswith(("$ ", "% ")):
            continue
        # bullet / numbered lists
        if re.match(r"([*+-]|\d+\.|#\.)\s", dedented[0]):
            items, cur = [], []
            for l in dedented:
                if re.match(r"([*+-]|\d+\.|#\.)\s", l):
                    if cur: items.append(" ".join(cur))
                    cur = [re.sub(r"^([*+-]|\d+\.|#\.)\s+", "", l)]
                else:
                    cur.append(l.strip())
            if cur: items.append(" ".join(cur))
            items = [inline(i) for i in items]
            if all(len(i) > 3 for i in items):
                out.append("\n".join(textwrap.fill(i, 77, initial_indent="- ", subsequent_indent="  ")
                                     for i in items))
            continue
        if ":" in first and re.match(r":\w[\w ]*:", first):
            continue                             # field lists
        text = inline(" ".join(l.strip() for l in dedented))
        literal_next = text.endswith("::")
        if literal_next:
            skip_deeper = ind
            text = re.sub(r"\s*::$", ":", text)
            if text == ":":
                continue
        if len(text) < 30 or "http" in text or not text[0].isalnum():
            continue
        out.append(textwrap.fill(text, 79))
    while out and len(out[-1]) < 80:            # no dangling headings at the end
        out.pop()
    return "\n\n".join(out)


def split_long(docs, limit=30_000):
    """Split very long documents at paragraph breaks so no single file dominates a batch."""
    out = []
    for d in docs:
        while len(d) > limit:
            cut = d.rfind("\n\n", 0, limit)
            cut = cut if cut > limit // 2 else limit
            out.append(d[:cut].strip()); d = d[cut:].strip()
        if d: out.append(d)
    return out


# ---------------------------------------------------------------- Markdown -> plain prose
def clean_md(src):
    src = re.sub(r"^---\n.*?\n---\n", "", src, flags=re.S)              # front matter
    src = re.sub(r"(```|~~~).*?\1", "", src, flags=re.S)                 # fenced code
    src = re.sub(r"<!--.*?-->", "", src, flags=re.S)
    out = []
    for p in re.split(r"\n\s*\n", src):
        lines = [l.rstrip() for l in p.splitlines() if l.strip()]
        if not lines or any(l.startswith(("    ", "\t", "|", "<", ">>>", "!")) for l in lines):
            continue                                                     # code, tables, html, images
        text = "\n".join(lines)
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)            # [text](url)
        text = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", text)
        text = re.sub(r"`([^`]+)`", r"\1", text)
        text = re.sub(r"\*\*([^*]+)\*\*|__([^_]+)__", lambda m: m.group(1) or m.group(2), text)
        text = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])|(?<!\w)_([^_\n]+)_(?!\w)",
                      lambda m: m.group(1) or m.group(2), text)               # *em* / _em_
        if re.match(r"#{1,6}\s", lines[0]) and len(lines) == 1:
            out.append(re.sub(r"^#+\s*", "", text).strip("# "))
            continue
        if re.match(r"([*+-]|\d+\.)\s", lines[0]):
            items = re.split(r"\n(?=(?:[*+-]|\d+\.)\s)", text)
            items = [re.sub(r"^([*+-]|\d+\.)\s+", "", i).replace("\n", " ").strip() for i in items]
            items = [i for i in items if len(i) > 3]
            if items:
                out.append("\n".join(textwrap.fill(i, 77, initial_indent="- ", subsequent_indent="  ")
                                     for i in items))
            continue
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) < 30 or "http" in text or not text[0].isalnum():
            continue
        out.append(textwrap.fill(text, 79))
    while out and len(out[-1]) < 80:
        out.pop()
    return "\n\n".join(out)


# ---------------------------------------------------------------- collectors
def read(f):
    try:
        return open(f, encoding="utf-8").read()
    except (UnicodeDecodeError, OSError):
        return ""


def mostly_ascii(text, allowed=20):
    """True if at most `allowed` characters are non-ASCII (the tokenizer maps those to '?')."""
    return text.isascii() or sum(1 for c in text if ord(c) > 127) <= allowed


def generated(text):
    head = text[:600].lower()
    return "do not edit" in head or "automatically generated" in head or "auto-generated" in head


def stdlib_code(lib):
    docs = []
    for f in sorted(glob.glob(os.path.join(lib, "**", "*.py"), recursive=True)):
        parts = os.path.relpath(f, lib).split(os.sep)
        if any(p in SKIP_STDLIB for p in parts) or parts[-1].startswith("test_"):
            continue
        t = read(f)
        if mostly_ascii(t) and 1_000 < len(t) < 250_000 and '"""' in t and not generated(t):
            docs.append(clean_code(t))
    return docs


def algos_code(root):
    docs = []
    for f in sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)):
        rel = os.path.relpath(f, root).split(os.sep)
        if rel[0] in SKIP_CODE_DIRS or os.path.basename(f).startswith(("__", "test_")):
            continue
        t = read(f)
        if t.isascii() and 400 < len(t) < 25_000 and '"""' in t:
            docs.append(clean_code(t))
    return docs


def library_code(root):
    docs = []
    for f in sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)):
        parts = os.path.relpath(f, root).lower().split(os.sep)
        base = parts[-1]
        if any(p in SKIP_LIB_PARTS for p in parts[:-1]) or base in ("setup.py", "conftest.py", "noxfile.py"):
            continue
        if base.startswith("test_") or base.endswith("_test.py") or \
                re.match(r"_.*(builtins|mapping|data|tables?)\.py$", base):
            continue
        t = read(f)
        if t.isascii() and 600 < len(t) < 60_000 and '"""' in t and not generated(t):
            docs.append(clean_code(t))
    return docs


def clean_prose(text, kind, is_pep=False):
    d = clean_md(text) if kind == "md" else clean_rst(text, is_pep)
    d = d.encode("ascii", "ignore").decode()    # docs are mostly ASCII; drop stray symbols
    d = "\n\n".join(p for p in d.split("\n\n") if "placed in the public domain" not in p)
    return dedup_paragraphs(d)


def python_docs(doc_root):
    docs = []
    for f in sorted(glob.glob(os.path.join(doc_root, "**", "*.rst"), recursive=True)):
        rel = os.path.relpath(f, doc_root).split(os.sep)
        if rel[0] in ("c-api", "includes", "tools") or rel[-1] == "changelog.rst":
            continue
        d = clean_prose(read(f), "rst")
        if d.count("\n\n") >= 4:
            docs.append(d)
    return docs


def pep_docs(pep_root):
    docs = []
    for f in sorted(glob.glob(os.path.join(pep_root, "pep-*.rst"))):
        d = clean_prose(read(f), "rst", is_pep=True)
        if d.count("\n\n") >= 4:
            docs.append(d)
    return docs


def library_docs(root):
    docs, files = [], []
    for ext in ("rst", "txt", "md"):
        files += glob.glob(os.path.join(root, "**", f"*.{ext}"), recursive=True)
    for f in sorted(files):
        parts = os.path.relpath(f, root).lower().split(os.sep)
        in_docs = any(p in ("docs", "doc") for p in parts[:-1])
        is_readme = len(parts) <= 2 and parts[-1].startswith("readme")
        if not (in_docs or is_readme) or any(p in SKIP_DOC_PARTS for p in parts[:-1]):
            continue
        if SKIP_DOC_NAMES.search(parts[-1]) or parts[-1].startswith(("requirements", "robots")):
            continue
        d = clean_prose(read(f), "md" if f.endswith(".md") else "rst")
        if d.count("\n\n") >= 3:
            docs.append(d)
    return docs


def take(docs, target):
    """Deterministic random subset of whole documents adding up to about `target` characters."""
    docs = sorted(docs)
    RNG.shuffle(docs)
    out, n = [], 0
    for d in docs:
        if n >= target:
            break
        out.append(d); n += len(d)
    return out


def per_library(libs, collect, cap):
    """Collect from every library, capped per library; returns (docs, {library: chars})."""
    pool, sizes = [], {}
    for name, root in libs.items():
        ds = take(split_long(dedup_docs(collect(root))), cap)
        sizes[name] = sum(map(len, ds))
        pool += ds
    return pool, sizes


# ---------------------------------------------------------------- notices
def find_license(root):
    hits = []
    for pat in ("LICENSE*", "LICENCE*", "COPYING*", "*/LICENSE*", "*/LICENCE*", "*/COPYING*"):
        hits += [f for f in glob.glob(os.path.join(root, pat)) if os.path.isfile(f)]
    return sorted(hits, key=len)[0] if hits else None


def write_notices(cache, path):
    git, libs = source_paths(cache)
    parts = ["# Third-party notices", "",
             "The training data is built by `prepare_data.py` from the sources below. The data",
             "itself is not stored in this repository; the trained model weights are derived from it.",
             "Earlier versions (v1, v2) used subsets of the same sources.", ""]

    def section(title, licence, root, link):
        parts.extend([f"## {title}", "", f"{link} (licence: {licence})", ""])
        f = find_license(root)
        if title.startswith("peps"):
            parts.extend(["    Each PEP states: \"This document is placed in the public domain or under",
                          "    the CC0-1.0-Universal license, whichever is more permissive.\"", ""])
        elif f:
            parts.extend("    " + l if l.strip() else "" for l in read(f).rstrip().splitlines())
            parts.append("")

    for name, (url, ref, _, licence) in GIT_SOURCES.items():
        section(f"{name} ({ref.split('/')[-1][:12]})", licence, git[name], url)
    for name, version, licence, *_ in PYPI_SOURCES:
        section(f"{name} {version}", licence, libs[name], f"https://pypi.org/project/{name}/{version}/")
    open(path, "w", encoding="utf-8").write("\n".join(parts).rstrip() + "\n")
    log(f"wrote {path}")


# ---------------------------------------------------------------- build
def build(cache, out_dir):
    git, libs = source_paths(cache)
    log("collecting and cleaning sources...")
    # prose first, so documentation paragraphs win the paragraph de-duplication over PEPs
    pydocs = python_docs(os.path.join(git["cpython"], "Doc"))
    libdocs, docs_sizes = per_library(libs, library_docs, PER_LIBRARY_DOCS)
    peps = pep_docs(os.path.join(git["peps"], "peps"))
    libcode, code_sizes = per_library(libs, library_code, PER_LIBRARY_CODE)
    pools = {
        "code: standard library": stdlib_code(os.path.join(git["cpython"], "Lib")),
        "code: TheAlgorithms": algos_code(git["algos"]),
        "code: libraries": libcode,
        "prose: Python documentation": pydocs,
        "prose: library documentation": libdocs,
        "prose: PEPs": peps,
    }
    docs, report = [], []
    for name, pool in pools.items():
        ds = take(split_long(dedup_docs(pool)), TARGETS[name])
        size = sum(map(len, ds))
        report.append((name, len(ds), size))
        log(f"  {name:30s} {len(ds):6d} docs {size:>12,} chars (budget {TARGETS[name]:,})")
        docs += ds
    docs = dedup_docs(docs)
    RNG.shuffle(docs)
    n_val = max(1, int(len(docs) * VAL_FRACTION))
    val, train = docs[:n_val], docs[n_val:]
    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, "train.txt"), "w", encoding="utf-8").write(SEP.join(train) + "\n")
    open(os.path.join(out_dir, "val.txt"), "w", encoding="utf-8").write(SEP.join(val) + "\n")
    digests = {f: hashlib.sha256(open(os.path.join(out_dir, f), "rb").read()).hexdigest()
               for f in ("train.txt", "val.txt")}
    code = sum(s for n, _, s in report if n.startswith("code"))
    total = sum(s for *_, s in report)
    log(f"train: {len(train)} docs, {sum(map(len, train)):,} chars | val: {len(val)} docs, "
        f"{sum(map(len, val)):,} chars | code {code / total:.0%}, prose {1 - code / total:.0%}")
    log("sha256: " + ", ".join(f"{f} {h[:16]}" for f, h in digests.items()))
    manifest = {"sources": {"git": {n: s[1] for n, s in GIT_SOURCES.items()},
                            "pypi": {n: v for n, v, *_ in PYPI_SOURCES}},
                "sections": {n: {"docs": d, "chars": s} for n, d, s in report},
                "library_code_chars": code_sizes, "library_docs_chars": docs_sizes,
                "train_chars": sum(map(len, train)), "val_chars": sum(map(len, val)), "sha256": digests}
    json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="fetch missing sources before building")
    ap.add_argument("--sources", default=None, help="source cache (default .cache/sources or MINI_GPT_SOURCES)")
    ap.add_argument("--data_dir", default=None, help="output folder (default data/ or MINI_GPT_DATA_DIR)")
    ap.add_argument("--notices", action="store_true", help="write THIRD_PARTY_NOTICES.md and exit")
    a = ap.parse_args()
    import time
    import runtime
    cache = os.path.abspath(os.path.expanduser(a.sources or os.environ.get("MINI_GPT_SOURCES")
                                               or os.path.join(runtime.REPO, ".cache", "sources")))
    t0 = time.time()
    if a.download:
        log(f"downloading sources into {cache} ...")
        download_all(cache)
        log(f"  done in {time.time() - t0:.0f}s")
    if a.notices:
        write_notices(cache, os.path.join(runtime.REPO, "THIRD_PARTY_NOTICES.md"))
    else:
        build(cache, runtime.data_dir(a.data_dir))
        log(f"total {time.time() - t0:.0f}s")
