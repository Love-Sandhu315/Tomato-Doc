"""
build_knowledge_base.py
=======================
Scrapes tomato disease information from authoritative sources
(UMN Extension, UC IPM, PlantVillage docs) and builds a
FAISS vector store for the RAG pipeline.

Run ONCE before starting the Streamlit app:
    python build_knowledge_base.py

Requirements:
    pip install langchain langchain-community langchain-google-genai
                faiss-cpu sentence-transformers beautifulsoup4
                requests tqdm
"""

import os, json, time, re
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────
VECTOR_STORE_PATH = "tomato_rag_db"
RAW_DOCS_PATH     = "raw_disease_docs.json"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # free, local, fast

CHUNK_SIZE    = 800
CHUNK_OVERLAP = 120

# PlantVillage class names → human readable (matches your model output)
CLASS_MAP = {
    "Tomato___Bacterial_spot":                    "Bacterial Spot",
    "Tomato___Early_blight":                      "Early Blight",
    "Tomato___Late_blight":                       "Late Blight",
    "Tomato___Leaf_Mold":                         "Leaf Mold",
    "Tomato___Septoria_leaf_spot":                "Septoria Leaf Spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Spider Mites",
    "Tomato___Target_Spot":                       "Target Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus":     "Yellow Leaf Curl Virus",
    "Tomato___Tomato_mosaic_virus":               "Tomato Mosaic Virus",
    "Tomato___healthy":                           "Healthy",
}

# ─────────────────────────────────────────────────────────────────
# SCRAPING SOURCES
# Each entry: (url, disease_tag, source_name)
# ─────────────────────────────────────────────────────────────────
SOURCES = [
    # UMN Extension — authoritative, clean HTML
    ("https://extension.umn.edu/disease-management/early-blight-tomato-and-potato",
     "Early Blight", "UMN Extension"),
    ("https://extension.umn.edu/disease-management/late-blight",
     "Late Blight", "UMN Extension"),
    ("https://extension.umn.edu/disease-management/tomato-leaf-mold",
     "Leaf Mold", "UMN Extension"),
    ("https://extension.umn.edu/disease-management/bacterial-spot-tomato-and-pepper",
     "Bacterial Spot", "UMN Extension"),
    ("https://extension.umn.edu/disease-management/septoria-leaf-spot-tomato",
     "Septoria Leaf Spot", "UMN Extension"),
    ("https://extension.umn.edu/disease-management/fusarium-wilt",
     "Fusarium Wilt", "UMN Extension"),
    ("https://extension.umn.edu/plant-diseases/tomato-leaf-spot-diseases",
     "Target Spot", "UMN Extension"),
    ("https://extension.umn.edu/plant-diseases/insects-and-diseases-tomatoes",
     "General Tomato Diseases", "UMN Extension"),

    # UC IPM — UC Davis pest management guides
    ("https://ipm.ucanr.edu/agriculture/tomato/early-blight/",
     "Early Blight", "UC IPM"),
    ("https://ipm.ucanr.edu/agriculture/tomato/late-blight/",
     "Late Blight", "UC IPM"),
    ("https://ipm.ucanr.edu/agriculture/tomato/bacterial-speck-and-spot/",
     "Bacterial Spot", "UC IPM"),
    ("https://ipm.ucanr.edu/agriculture/tomato/tomato-yellow-leaf-curl/",
     "Yellow Leaf Curl Virus", "UC IPM"),
    ("https://ipm.ucanr.edu/agriculture/tomato/spider-mites/",
     "Spider Mites", "UC IPM"),
    ("https://ipm.ucanr.edu/agriculture/tomato/gray-leaf-spot/",
     "Target Spot", "UC IPM"),
]

# ─────────────────────────────────────────────────────────────────
# HAND-WRITTEN FALLBACK DOCUMENTS
# Used for diseases that are hard to scrape reliably
# ─────────────────────────────────────────────────────────────────
FALLBACK_DOCS = [
    {
        "disease":  "Yellow Leaf Curl Virus",
        "source":   "Expert Knowledge Base",
        "url":      "internal",
        "content":  """
Tomato Yellow Leaf Curl Virus (TYLCV)

OVERVIEW:
Tomato Yellow Leaf Curl Virus is one of the most devastating diseases of tomato worldwide.
It is caused by a begomovirus transmitted exclusively by the silverleaf whitefly (Bemisia tabaci).

SYMPTOMS:
- Leaves curl upward and inward (cupping)
- Leaf edges turn yellow (chlorosis)
- Leaves become thick and leathery
- Internodes shorten, giving plants a bushy appearance
- Flowers drop, severely reducing fruit set
- Young infected plants may never produce fruit
- Symptoms appear 2-3 weeks after infection

CAUSES:
- Virus transmitted by Bemisia tabaci (silverleaf whitefly)
- Whiteflies acquire virus after 15-30 minutes of feeding on infected plants
- Virus can be transmitted to healthy plants within 30 minutes
- No mechanical or seed transmission
- Weed hosts can serve as virus reservoirs

TREATMENT:
- No cure once infected; infected plants should be removed immediately
- Control whitefly populations using imidacloprid or spirotetramat
- Apply insecticidal soap or neem oil for organic control
- Use reflective mulches to repel whiteflies
- Install yellow sticky traps for monitoring

PREVENTION:
- Plant TYLCV-resistant or tolerant varieties (look for TY designation)
- Use insect-proof netting in seedling nurseries
- Remove and destroy infected plants immediately
- Control weeds that harbor whiteflies
- Avoid planting near older infected crops
- Quarantine new transplants for observation

SEVERITY: Very High
PATHOGEN TYPE: Virus (Begomovirus)
MANAGEMENT DIFFICULTY: High — no chemical cure exists
        """,
    },
    {
        "disease":  "Tomato Mosaic Virus",
        "source":   "Expert Knowledge Base",
        "url":      "internal",
        "content":  """
Tomato Mosaic Virus (ToMV)

OVERVIEW:
Tomato Mosaic Virus is a highly stable tobamovirus that can persist in soil and
plant debris for years. It is mechanically transmitted and spreads rapidly through
human handling, tools, and clothing.

SYMPTOMS:
- Mosaic pattern of light and dark green areas on leaves
- Leaves may be distorted, wrinkled, or fern-like (fernleaf symptom)
- Younger leaves narrow and twisted
- Yellow streaks or spots on leaves
- Stunted plant growth
- Fruit may show yellow spots, uneven ripening, or internal browning
- Brown streaking of vascular tissue in severe infections

CAUSES:
- Tobamovirus — one of the most stable plant viruses known
- Spreads by contact: hands, tools, clothing, insects
- Survives in plant debris, soil, seed coat for up to 2 years
- Tobacco products can carry the virus (smokers should wash hands)
- Infected seeds are a primary source

TREATMENT:
- No chemical cure; infected plants must be removed and destroyed
- Do not compost infected plants — bury or burn
- Disinfect all tools with 10% bleach solution or 70% ethanol
- Wash hands thoroughly before handling healthy plants

PREVENTION:
- Use certified virus-free or heat-treated seed
- Plant resistant varieties (Tm-2 gene confers resistance)
- Wash hands with soap before working with plants, especially after smoking
- Disinfect tools between plants during pruning/harvesting
- Control aphids and other insects that may mechanically spread virus
- Remove and destroy infected plants immediately

SEVERITY: High
PATHOGEN TYPE: Virus (Tobamovirus)
MANAGEMENT DIFFICULTY: High — prevention is the only strategy
        """,
    },
    {
        "disease":  "Spider Mites",
        "source":   "Expert Knowledge Base",
        "url":      "internal",
        "content":  """
Two-Spotted Spider Mite (Tetranychus urticae) on Tomato

OVERVIEW:
Two-spotted spider mites are among the most economically important pests of tomato,
especially in hot, dry conditions. They are not insects but arachnids, making many
insecticides ineffective.

SYMPTOMS:
- Tiny yellow or white stippling (speckles) on upper leaf surface
- Leaves turn bronze, yellow, then brown as damage worsens
- Fine silky webbing on underside of leaves and between stems
- Leaves eventually dry out and drop
- Severe infestations can defoliate an entire plant in weeks
- Tiny (0.5mm) yellowish-green mites visible with hand lens on leaf undersides

CAUSES:
- Tetranychus urticae — reproduces rapidly in hot (>27°C), dry conditions
- Populations can double in 5-7 days under favorable conditions
- Dusty conditions and water stress promote outbreaks
- Broad-spectrum insecticides kill natural predators, triggering outbreaks
- Resistance to miticides develops rapidly

TREATMENT:
- Apply miticides: abamectin, bifenazate, or spiromesifen
- Rotate chemical classes to prevent resistance
- For organic control: neem oil, insecticidal soap, or sulfur sprays
- Apply in the evening to reduce phytotoxicity
- Ensure thorough coverage of leaf undersides
- Release predatory mites (Phytoseiulus persimilis) for biological control

PREVENTION:
- Monitor weekly with hand lens, especially in hot dry weather
- Maintain adequate soil moisture — water-stressed plants are more susceptible
- Avoid dusty conditions around plants
- Avoid unnecessary broad-spectrum insecticide applications
- Encourage natural predators (lacewings, predatory mites)

SEVERITY: Medium to High (depending on infestation level)
PATHOGEN TYPE: Arachnid pest (not a fungal/bacterial pathogen)
MANAGEMENT DIFFICULTY: Medium — resistance is a common problem
        """,
    },
    {
        "disease":  "Healthy",
        "source":   "Expert Knowledge Base",
        "url":      "internal",
        "content":  """
Healthy Tomato Plant

OVERVIEW:
A healthy tomato leaf shows no signs of infection, pest damage, or nutrient deficiency.
Maintaining plant health through good cultural practices is the most cost-effective
disease management strategy.

CHARACTERISTICS OF A HEALTHY PLANT:
- Deep green, firm leaves with no spots, lesions, or discoloration
- Uniform leaf shape without curling, crinkling, or distortion
- Strong upright stems
- No visible insects, webbing, or fungal growth
- Vigorous growth with regular flowering and fruit set

MAINTENANCE RECOMMENDATIONS:
- Water at the base of the plant, not overhead, to reduce foliar wetness
- Water consistently to avoid stress — irregular watering causes blossom end rot
- Apply balanced fertiliser; avoid excess nitrogen which promotes foliage over fruit
- Stake or cage plants for good air circulation
- Mulch soil to retain moisture, regulate temperature, and prevent soil splash
- Rotate crops — do not plant tomatoes in the same spot more than once every 3 years
- Scout plants weekly for early signs of disease or pest pressure
- Remove and destroy any infected leaves immediately

PREVENTIVE FUNGICIDE SCHEDULE (optional):
- Begin copper-based fungicide applications at first sign of wet weather
- Alternate fungicide classes to prevent resistance development

SEVERITY: None
        """,
    },
    {
        "disease":  "Septoria Leaf Spot",
        "source":   "Expert Knowledge Base",
        "url":      "internal",
        "content":  """
Septoria Leaf Spot of Tomato

OVERVIEW:
Septoria leaf spot is one of the most common and destructive foliar diseases of
tomato in humid regions. It rarely kills plants outright but can cause severe
defoliation, reducing yield and exposing fruit to sunscald.

SYMPTOMS:
- Numerous small (1/8 to 1/4 inch), circular spots with dark brown borders
- Centres of spots are grey to tan with a lighter centre
- Tiny, dark pycnidia (fungal fruiting bodies) visible in spot centres
- Lower leaves affected first; disease progresses upward
- Heavily infected leaves turn yellow and drop
- Stems, calyxes and petioles may also be infected

CAUSES:
- Caused by fungus Septoria lycopersici
- Spores spread by rain splash, irrigation water, insects, and tools
- Favoured by warm (60-80°F), wet, humid conditions
- Overwinters in infected plant debris and on solanaceous weeds
- Long wet periods (several hours of leaf wetness) trigger infection

TREATMENT:
- Apply chlorothalonil, mancozeb, or copper-based fungicides
- Begin applications when first symptoms appear or at first prolonged wet period
- Repeat every 7-10 days during wet weather
- Remove heavily infected lower leaves to slow spread

PREVENTION:
- Use certified disease-free seed
- Stake plants and space adequately for air circulation
- Use drip irrigation or water at soil level — avoid wetting foliage
- Mulch soil to reduce rain splash of spores
- Rotate crops for at least 2 years
- Remove and destroy all crop debris at end of season
- Control solanaceous weeds near the garden

SEVERITY: Medium to High
PATHOGEN TYPE: Fungal (Septoria lycopersici)
MANAGEMENT DIFFICULTY: Medium — responds well to fungicide programs
        """,
    },
]

# ─────────────────────────────────────────────────────────────────
# SCRAPER
# ─────────────────────────────────────────────────────────────────
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

def scrape_url(url: str, disease: str, source: str) -> dict | None:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # Remove nav/footer/scripts
        for tag in soup(["nav", "footer", "script", "style",
                         "header", "aside", "form"]):
            tag.decompose()

        # Try article / main content first
        main = (
            soup.find("article") or
            soup.find("main") or
            soup.find("div", class_=re.compile(r"content|article|body|entry", re.I)) or
            soup.find("body")
        )

        raw = main.get_text(separator="\n", strip=True) if main else ""

        # Clean up whitespace
        lines   = [l.strip() for l in raw.splitlines() if l.strip()]
        content = "\n".join(lines)

        if len(content) < 200:
            return None

        # Cap to 8000 chars to avoid excessively large chunks
        content = content[:8000]

        return {
            "disease": disease,
            "source":  source,
            "url":     url,
            "content": f"DISEASE: {disease}\nSOURCE: {source}\nURL: {url}\n\n{content}",
        }
    except Exception as e:
        print(f"  ✗ Failed {url}: {e}")
        return None


def build_raw_docs() -> list[dict]:
    docs = []

    print("=" * 55)
    print("  SCRAPING DISEASE INFORMATION")
    print("=" * 55)

    for url, disease, source in tqdm(SOURCES, desc="Scraping"):
        print(f"\n  → {disease}  ({source})")
        doc = scrape_url(url, disease, source)
        if doc:
            docs.append(doc)
            print(f"    ✅ {len(doc['content'])} chars")
        else:
            print(f"    ⚠️  Skipped (could not extract content)")
        time.sleep(1.2)   # polite delay

    # Add fallback documents
    print(f"\n  Adding {len(FALLBACK_DOCS)} hand-written fallback documents...")
    docs.extend(FALLBACK_DOCS)

    print(f"\n  Total documents collected: {len(docs)}")
    return docs


# ─────────────────────────────────────────────────────────────────
# VECTOR STORE BUILDER
# ─────────────────────────────────────────────────────────────────
def build_vector_store(docs: list[dict]):
    print("\n" + "=" * 55)
    print("  BUILDING VECTOR STORE")
    print("=" * 55)

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    from langchain_core.documents import Document

    lc_docs = []
    for doc in docs:
        chunks = splitter.split_text(doc["content"])
        for chunk in chunks:
            lc_docs.append(Document(
                page_content=chunk,
                metadata={
                    "disease": doc["disease"],
                    "source":  doc["source"],
                    "url":     doc.get("url", "internal"),
                }
            ))

    print(f"  Total chunks: {len(lc_docs)}")

    # Embed using local sentence-transformers (no API key needed)
    print(f"  Loading embeddings model: {EMBED_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print("  Building FAISS index...")
    vector_store = FAISS.from_documents(lc_docs, embeddings)

    # Save to disk
    vector_store.save_local(VECTOR_STORE_PATH)
    print(f"  ✅ Vector store saved → {VECTOR_STORE_PATH}/")

    return vector_store


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Scrape
    docs = build_raw_docs()

    # 2. Save raw docs for inspection
    with open(RAW_DOCS_PATH, "w") as f:
        json.dump(docs, f, indent=2)
    print(f"\nRaw docs saved → {RAW_DOCS_PATH}")

    # 3. Build vector store
    build_vector_store(docs)

    print("\n✅ Knowledge base ready!")
    print(f"   Run the app with:  streamlit run app.py")
