"""Local literature retrieval, Reactome links, and optional grounded chat."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import re

from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class Evidence:
    id: str
    title: str
    topic: str
    year: int | None
    summary: str
    url: str
    keywords: str


PATHWAYS = (
    ("G01", "ERBB2", "Signaling by ERBB2",
     "Reactome describes signaling through ERBB2 and its partnership with EGFR in receptor dimers.",
     "R-HSA-1227986", "HER2 EGFR RTK receptor"),
    ("G02", "EGFR", "Signaling by EGFR in cancer",
     "Reactome compares signaling by constitutively active EGFR variants with wild-type EGFR signaling.",
     "R-HSA-1643713", "RTK receptor"),
    ("G03", "BRAF", "RAF/MAP kinase cascade",
     "BRAF is a RAF-family component of the kinase cascade that relays signals downstream of RAS.",
     "R-HSA-5673001", "RAF MEK MAPK ERK RAS"),
    ("G04", "KRAS", "RAS mutants bind inactive RAF",
     "Reactome describes interaction of mutant RAS with RAF in the context of aberrant MAPK signaling.",
     "R-HSA-6802908", "RAF MEK MAPK ERK RAS"),
    ("G05", "PIK3CA", "Constitutive PI3K signaling in cancer",
     "The pathway includes gain-of-function changes in PIK3CA, which encodes the p110alpha catalytic subunit.",
     "R-HSA-2219530", "PI3K AKT catalytic subunit"),
    ("G06", "PTEN", "PTEN loss of function in cancer",
     "Reactome places loss of PTEN function in its PI3K/AKT cancer signaling pathway.",
     "R-HSA-5674404", "PI3K AKT tumor suppressor"),
    ("G07", "TP53", "TP53 transcriptional regulation of cell-cycle genes",
     "Reactome curates transcriptional regulation of cell-cycle genes by TP53.",
     "R-HSA-6791312", "p53 CDKN1A cell cycle DNA damage"),
)
VARIANTS = (
    ("V01", "KRAS", "G12D", "p.Gly12Asp", "rs121913529", "https://www.ncbi.nlm.nih.gov/snp/rs121913529"),
    ("V02", "BRAF", "V600E", "p.Val600Glu", "rs113488022", "https://www.ncbi.nlm.nih.gov/snp/rs113488022"),
    ("V03", "EGFR", "L858R", "p.Leu858Arg", "VCV000016609", "https://www.ncbi.nlm.nih.gov/clinvar/variation/16609/"),
)


@lru_cache(maxsize=1)
def library():
    path = Path(__file__).resolve().parents[1] / "data" / "literature.json"
    return tuple(Evidence(**item) for item in json.loads(path.read_text(encoding="utf-8")))


def graph_evidence():
    pathways = [
        Evidence(key, f"{gene} · {pathway}", "Pathways", None, summary,
                 f"https://reactome.org/content/detail/{identifier}", aliases)
        for key, gene, pathway, summary, identifier, aliases in PATHWAYS
    ]
    variants = [
        Evidence(key, f"{gene} {short}", "Variants", None,
                 f"{gene} {short} is the protein substitution {protein}, indexed as {identifier}.",
                 url, f"{protein} {identifier} HGVS protein substitution")
        for key, gene, short, protein, identifier, url in VARIANTS
    ]
    return tuple(pathways + variants)


def gene_edges(gene):
    return tuple(item for item in graph_evidence() if item.title.split()[0] == gene)


@lru_cache(maxsize=1)
def index():
    entries = library() + graph_evidence()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    matrix = vectorizer.fit_transform(
        f"{item.title} {item.title} {item.summary} {item.keywords}" for item in entries
    )
    return entries, vectorizer, matrix


def retrieve(question, topic="All topics", limit=3):
    entries, vectorizer, matrix = index()
    scores = (matrix @ vectorizer.transform([question]).T).toarray()[:, 0]
    words = set(re.findall(r"[a-z0-9]+", question.lower()))
    for i, item in enumerate(entries):
        entity = item.title.split()[0].lower()
        if item.id[0] in "GV" and entity in words:
            scores[i] += 0.20
        if item.id.startswith("V") and (
            item.title.split()[1].lower() in words
            or any(alias.lower() in question.lower() for alias in item.keywords.split()[:2])
        ):
            scores[i] += 0.32
    ranked = sorted(
        ((float(score), item) for score, item in zip(scores, entries)
         if topic == "All topics" or item.topic == topic),
        key=lambda pair: pair[0], reverse=True,
    )
    if not ranked or ranked[0][0] < 0.14:
        return ()
    cutoff = max(0.14, ranked[0][0] * 0.45)
    return tuple(item for score, item in ranked[:limit] if score >= cutoff)


def local_model():
    model = os.environ.get("GENOMICS_OLLAMA_MODEL", "").strip()
    if re.fullmatch(r"[A-Za-z0-9_.:/-]{1,120}", model) and "cloud" not in model.lower():
        return model
    return ""


def synthesize(question, evidence, model):
    """Return claims with validated source IDs, or fall back to retrieved excerpts."""
    sources = {item.id for item in evidence}
    schema = {
        "type": "object", "required": ["claims"],
        "properties": {
            "claims": {
                "type": "array", "maxItems": 4,
                "items": {
                    "type": "object", "required": ["text", "source_id"],
                    "properties": {
                        "text": {"type": "string"},
                        "source_id": {"type": "string", "enum": sorted(sources)},
                    },
                },
            }
        },
    }
    payload = {
        "model": model, "stream": False, "format": schema,
        "options": {"temperature": 0, "num_predict": 350},
        "messages": [{
            "role": "system",
            "content": (
                "You help with cancer genomics research literature. Use only supplied source summaries. "
                "Write short standalone statements in plain text and cite one source ID per claim. "
                "Return an empty claims array if the sources do not answer the question. "
                "Do not provide patient-specific conclusions, diagnosis, treatment or dosing advice."
            ),
        }, {
            "role": "user",
            "content": json.dumps({"question": question, "sources": [asdict(item) for item in evidence]}),
        }],
    }
    connection = HTTPConnection("127.0.0.1", 11434, timeout=25)
    try:
        connection.request("POST", "/api/chat", json.dumps(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            return None
        body = json.loads(response.read(128_000))
        claims = json.loads(body["message"]["content"])["claims"]
        if not isinstance(claims, list) or len(claims) > 4:
            return None
        result = []
        for claim in claims:
            source_id, text = claim["source_id"], claim["text"]
            if source_id not in sources or not isinstance(text, str) or not 0 < len(text.strip()) <= 500:
                return None
            result.append((text.strip(), source_id))
        return tuple(result)
    except (OSError, HTTPException, ValueError, KeyError, TypeError):
        return None
    finally:
        connection.close()
