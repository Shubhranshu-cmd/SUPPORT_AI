import os
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, ClassVar

from pydantic_settings import BaseSettings
from dotenv import load_dotenv
import psutil

load_dotenv()

logger = logging.getLogger(__name__)


@dataclass
class ModelTier:
    min_ram_gb: float
    model: str


MODELS = [
    ModelTier(4096, "voyage-large-2"),
    ModelTier(3072, "voyage-multimodal-3.5"),
    ModelTier(2048, "BAAI/bge-en-icl"),
    ModelTier(2048, "nvidia/NV-Embed-v2"),
    ModelTier(1536, "thenlper/gte-large"),
    ModelTier(1536, "cohere/embed-v4"),
    ModelTier(1536, "Qwen/Qwen3-VL-Embedding"),
    ModelTier(1024, "zembed-1"),
    ModelTier(1024, "Harrier-0.6B"),
    ModelTier(1024, "Salesforce/SFR-Embedding-Mistral"),
    ModelTier(1024, "Qwen/Qwen3-Embedding"),
    ModelTier(1024, "google/gemini-embedding-2"),
    ModelTier(1024, "jinaai/jina-embeddings-v4"),
    ModelTier(1024, "BAAI/bge-m3"),
    ModelTier(768, "OpenAI/text-embedding-3-large"),
    ModelTier(768, "jinaai/jina-embeddings-v3"),
    ModelTier(768, "intfloat/e5-mistral-7b-instruct"),
    ModelTier(512, "infgrad/stella_en_1.5B_v5"),
    ModelTier(1024, "Qwen/Qwen3-Embedding-8B"),
    ModelTier(512, "BAAI/bge-m3"),
    ModelTier(256, "jinaai/jina-embeddings-v3"),
    ModelTier(128, "intfloat/e5-mistral-7b-instruct"),
    ModelTier(64, "BAAI/bge-large-en-v1.5"),
    ModelTier(32, "nomic-ai/nomic-embed-text-v2"),
    ModelTier(16, "sentence-transformers/all-mpnet-base-v2"),
    ModelTier(8, "intfloat/e5-base-v2"),
    ModelTier(4, "sentence-transformers/all-MiniLM-L12-v2"),
    ModelTier(0.5, "sentence-transformers/all-MiniLM-L6-v2"),
]

ram_gb = psutil.virtual_memory().total / (1024 ** 3)

EMBED_MODEL = MODELS[-1].model
for tier in MODELS:
    if ram_gb >= tier.min_ram_gb:
        EMBED_MODEL = tier.model
        break

logger.info(f"📊 System RAM: {ram_gb:.1f}GB | Selected embedding model: {EMBED_MODEL}")

def get_embed_model() -> str:
    """Get embedding model, with override support"""
    env_model = os.getenv("EMBED_MODEL")
    if env_model:
        logger.info(f"⚙️ Using environment-specified embedding model: {env_model}")
        return env_model
    
    force_fast = os.getenv("FORCE_FAST_EMBED", "").lower() in ("true", "1", "yes")
    if force_fast:
        fast_model = "sentence-transformers/all-MiniLM-L6-v2"
        logger.info(f"⚡ Using fast embedding model: {fast_model} (FORCE_FAST_EMBED=true)")
        return fast_model
    
    return EMBED_MODEL

class Config(BaseSettings):
    """Secure configuration for RAG Support AI using Pydantic Settings"""

    PROJECT_NAME: ClassVar[str] = "Support AI"
    VERSION: ClassVar[str] = "1.3.7"
    DEBUG: bool = False

    OPENROUTER_API_KEY: str = ""
    HUGGINGFACE_API_KEY: str = ""

    API_URL: str = "https://openrouter.ai/api/v1"
    CURRENT_MODEL: str = "nvidia/nemotron-3-ultra-500b-a55b:free"

    # Paths
    UPLOAD_DIR: Path = Path("data/uploads")
    INDEX_DIR: Path = Path("data/index")
    LOG_DIR: Path = Path("logs")

    AVAILABLE_MODELS: List[str] = [
    "01-ai/Yi-1.5-34B",
    "BAAI/InternVL-2.5",
    "Blackfrost-AI/CYBER-FROST-3.8-BF16",
    "BugTraceAI/BugTraceAI-CORE-Apex-26b",
    "BugTraceAI/BugTraceAI-CORE-Ultra-27B-Q6",
    "Claude Mythos 5.1-free",
    "CohereForAI/c4ai-command-a-plus",
    "DeepSeek/DeepSeek-V4.1-Flash-1017",
    "EleutherAI/gpt-neo-125M",
    "Etalab/Pythia",
    "IBM/granite",
    "LGAI-EXAONE/K-EXAONE-236B-A23B",
    "NousResearch/Nous-Hermes-2-Yi-34B",
    "Qwen/Qwen3-Coder-Next",
    "Qwen/Qwen3.6-27B",
    "Qwen/Qwen3.6-Plus",
    "Qwen/Qwen3.7-Max",
    "Qwen/Qwen3.7-Plus",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen3.8-27B-Cyber-agentic",
    "Qwen/Qwen3.8-27B-Cybersecurity",
    "Qwen/Qwen3.8-Flash-Next",
    "Qwen/Qwen3.8-Max",
    "SambaNova/sambanova-3-8b",
    "SiliconFlow/silicon-1-7b",
    "Soaperloafidksum/LOREA-cyber-coder-30B-A3B-v4.2",
    "THUDM/glm-5.1",
    "Undi95/ReMM-SL-7B",
    "WhiteRabbitNeo/DeepHat-V2",
    "XiaomiMiMo/MiMo-72B-A52B-RL",
    "XiaomiMiMo/MiMo-V2.6-Pro",
    "ai-sage/GigaChat-3-Ultra-Preview",
    "ai-sage/Kandinsky-5.0",
    "ai21/ai21-studio-1b:free",
    "ai21labs/Jamba-1.5-Large",
    "ai21labs/Jamba-Large-1.7",
    "aisingapore/sea-lion-7b-instruct",
    "aleph-alpha/aleph-alpha-1b:free",
    "aleph-alpha/luminous-supreme",
    "amazon/bedrock/amazon.titan-1b:free",
    "amazon/nova-2-pro",
    "amazon/nova-2.5-sonic",
    "anthropic/claude-4.3-1b:free",
    "anthropic/claude-5.1-1b:free",
    "anthropic/claude-fable-5",
    "anthropic/claude-fable-5.1",
    "anthropic/claude-haiku-5.5",
    "anthropic/claude-haiku-5.5-free",
    "anthropic/claude-mythos-5",
    "anthropic/claude-mythos-5.1",
    "anthropic/claude-next",
    "anthropic/claude-opus-4.6",
    "anthropic/claude-opus-4.8",
    "anthropic/claude-opus-5",
    "anthropic/claude-opus-5.5",
    "anthropic/claude-sonnet-4-6",
    "anthropic/claude-sonnet-4-6-re",
    "anthropic/claude-sonnet-5.5",
    "antropic/claude-2.3-100k:free",
    "apple/apple-foundation-models-3",
    "apple/avalon-1b:free",
    "auto-research/auto-researcher-7b",
    "baidu/ernie-5.0",
    "bigscience/bloom-560m",
    "black-forest-labs/FLUX.1-Krea-dev",
    "bytedance-seed/seed-1.6",
    "bytedance/doubao-seed-2.1-pro",
    "character-ai/character-glm-4",
    "ciphertext-labs/Abyss-CC-27B",
    "cisco/foundation-sec-8b-II",
    "cloudflare/clef",
    "cloudflare/clef-flash",
    "cloudflare/clef-omni",
    "cohere/command-a",
    "cohere/command-xlarge-nightly:free",
    "cve-guard/CVE-Hunter-9B",
    "deepseek-ai/DeepSeek-V3",
    "deepseek-ai/DeepSeek-V4-Fable",
    "deepseek-ai/DeepSeek-V4-Flash",
    "deepseek-ai/DeepSeek-V4-Flash-0731",
    "deepseek-ai/DeepSeek-V4-Flash-Vision",
    "deepseek-ai/DeepSeek-V4-Flash-Vision-Cybersecurity",
    "deepseek-ai/DeepSeek-V4-Pro",
    "deepseek-ai/DeepSeek-V4-Pro-0813",
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "deepseek/deepseek-r1",
    "deepseek/deepseek-r1-distill-llama-70b:free",
    "deepseek/deepseek-r1-distill:free",
    "deepseek/deepseek-v4-flash:free",
    "firmagent/firmagent-fw-14b",
    "garage-ai/garage-llm-2",
    "gewsefa/pentest-v2",
    "google/embeddinggemma-2",
    "google/flan-t5-small",
    "google/gemini-3-deep-think",
    "google/gemini-3.1-flash-lite",
    "google/gemini-3.1-pro",
    "google/gemini-3.1-pro-cyber",
    "google/gemini-3.5-flash",
    "google/gemini-3.5-flash-lite",
    "google/gemini-3.5-pro",
    "google/gemini-4-argon",
    "google/gemini-omni",
    "google/gemma-4-26b-a4b-it-cybersecurity",
    "google/gemma-4-31b-it:free",
    "google/learnlm",
    "google/nano-banana-2.1",
    "google/veo-3",
    "gpt-5.5b:free",
    "gpt-oss-120b:free",
    "huggingface/transformers-1b:free",
    "inclusionai/ling-3.1-flash",
    "inclusionai/ling-3.1-flash-1019",
    "inflection-ai/inflection-3",
    "jetbrains/mellum2.1",
    "klingai/kling-2.0",
    "lg/clairvoyant-1b:free",
    "lightricks/ltx-2.5",
    "liquid-ai/d1-3b",
    "liquid-ai/d1-omni-600m",
    "llama-4-maverick:free",
    "llm-jp/llm-jp-3-172b-instruct3",
    "luong/xOffense-qwen3-32b",
    "maritaca-ai/sabia-3",
    "meta-llama/llama-4-maverick:free",
    "meta/muse-glimmer",
    "meta/muse-spark",
    "meta/muse-spark-1.1:free",
    "meta/muse-spark-open",
    "meta/muse-wonder-1.0",
    "meta/muse-wonder-full",
    "microsoft/kosmos-3",
    "microsoft/mai-code-1-flash",
    "microsoft/mai-thinking-1",
    "microsoft/mai-transcribe-2-streaming",
    "microsoft/mai-voice-2.1",
    "microsoft/mai-voice-2.1-flash",
    "microsoft/microsoft-decision-1",
    "microsoft/phi-4-1.5b-it:free",
    "midjourney/v7",
    "minimax/minimax-h3",
    "minimax/minimax-m2.7",
    "minimax/minimax-m3.1-flash",
    "minimax/text-01",
    "mistral/mistral-7b-instruct-v0.1:free",
    "mistralai/Mistral-Large-3",
    "mistralai/Mistral-Large-4",
    "mistralai/Mistral-Large-4-preview",
    "mistralai/Mistral-Medium-3.5",
    "mistralai/Mistral-Small-4",
    "mistralai/glm-5.3-omniscient:free",
    "mistralai/mistral-large-4:free",
    "mistralai/mistral-medium-3.5-32b-instruct:free",
    "mistralai/mistral-small-3.1-24b-instruct:free",
    "moonshotai/Kimi-K2-Thinking",
    "moonshotai/Kimi-K3",
    "moonshotai/kimi-k2.10-omniscient",
    "moonshotai/kimi-k2.5",
    "moonshotai/kimi-k2.6",
    "moonshotai/kimi-k2.6:free",
    "moonshotai/kimi-k2.7-code",
    "moonshotai/kimi-k2.8-vision",
    "moonshotai/kimi-k2.9-omniscient",
    "moonshotai/kimi-k3.1-flash",
    "moonshotai/kimi-k3.1-pro",
    "moonshotai/kimi-k3.1-pro-highspeed",
    "mosaicml/mpt-30b-instruct",
    "mrphrazer/reverser-ai",
    "naver-clova-ix/HyperCLOVA-x-SEED-Think-32B",
    "naver/clova-1b:free",
    "nex-agi/nex-n2-pro:free",
    "nousresearch/hermes-3-llama-3.1-405b:free",
    "nullhouse/NullOpus-32B-v3",
    "nvidia/Nemotron-Nano-12B-v2-VL",
    "nvidia/nemotron-3-nano-omni",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "nvidia/nemotron-3-ultra",
    "nvidia/nemotron-3-ultra-500b-a55b:free",
    "nvidia/nemotron-3.5-bolt-74b-a9b",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nvidia/nemotron-3.5-super-vl",
    "openai/gpt-5.4",
    "openai/gpt-5.4-cyber",
    "openai/gpt-5.4-nano:free",
    "openai/gpt-5.5",
    "openai/gpt-5.5-codex",
    "openai/gpt-5.5-instant",
    "openai/gpt-5.5-pro",
    "openai/gpt-5.5-thinking",
    "openai/gpt-5.6",
    "openai/gpt-5.6-cyber",
    "openai/gpt-5.6-sol",
    "openai/gpt-6",
    "openai/gpt-6-astra",
    "openai/gpt-6-astra-free",
    "openai/gpt-6-pro-parallel-agents",
    "openai/gpt-6.1-solaris-free",
    "openai/sora",
    "openai:gpt-oss-120b:free",
    "openchat/openchat-3.6-8b",
    "openrouter/free",
    "openrouter/owl-alpha",
    "ostorlab/NeuroSploit-13B",
    "ostorlab/PentestGPT-7B",
    "perplexity/pplx-decider-v1.1-27b",
    "perplexity/pplx-embed-v2-late-0.6b",
    "perplexity/pplx-embed-v2-late-9b",
    "perplexity/sonar",
    "pfnet/plamo-100b",
    "pplx-decider-v1.2:free",
    "qwen/qwen3-1.7b-cyber",
    "qwen/qwen3-coder:free",
    "qwen/qwen3.5-omni",
    "qwen3/qwen3.6b:free",
    "recursive-thinking/rt-1-32b",
    "rehan-remade/universal-modder",
    "reka/reka-edge-2603",
    "replit/replit-code-v1_5-3b",
    "reveng-ai/reveng-foundation",
    "sakana/fugu-cyber",
    "sakana/fugu-ultra-v2",
    "sakana/namazu",
    "sakana/sakana-1b:free",
    "samsung/phoenix-1b:free",
    "sarvamai/sarvam-105b",
    "sarvamai/sarvam-30b",
    "sdaia/allam-1-13b-instruct",
    "self-rewriting-models/SRM-7B",
    "squ11z1/Mythoseek",
    "stabilityai/stablelm-3b-4e1t",
    "stepfun/step-3.5-flash",
    "tencent/hunyuan-3.5-pro",
    "tencent/hunyuan-large-3",
    "tii/falcon-3",
    "tiiuae/falcon-7b-instruct",
    "together/StripedHyena",
    "upstage/SOLAR-10.7B-Instruct",
    "x-ai/grok-4-20-heavy",
    "x-ai/grok-4-3",
    "x-ai/grok-4.6",
    "x-ai/grok-4.7b:free",
    "x-ai/grok-voice-3.0",
    "xai/xai-3-7b:free",
    "xoffense/xoffense-v2",
    "yandex/alice-ai-1.0",
    "yi-lightning-01",
    "zai-org/GLM-5.2",
    "zai-org/GLM-5.3",
    "zai-org/GLM-5.3-Flash-Cybersecurity",
    "zai-org/glm-5.3-fast",
    "zhipuai/glm-4.7-flash:free",
]

    class Config:
        env_file = ".env"
        case_sensitive = False
        extra = "allow"

    def __init__(self, **data):
        super().__init__(**data)
        self.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        self.INDEX_DIR.mkdir(parents=True, exist_ok=True)
        self.LOG_DIR.mkdir(parents=True, exist_ok=True)

    @classmethod
    def get_api_key(cls) -> str:
        """Safely retrieve API key from environment"""
        config = cls()
        key = config.OPENROUTER_API_KEY or config.HUGGINGFACE_API_KEY
        if not key:
            raise ValueError(
                "No API key configured. Set OPENROUTER_API_KEY or HUGGINGFACE_API_KEY environment variables."
            )
        return key

    @classmethod
    def get_available_models(cls) -> List[str]:
        return list(cls.AVAILABLE_MODELS)

    @classmethod
    def get_current_model(cls) -> str:
        env = os.getenv("CURRENT_MODEL")
        if env:
            return env
        return cls().CURRENT_MODEL

    @classmethod
    def get_api_url(cls) -> str:
        return cls().API_URL

    @classmethod
    def get_debug(cls) -> bool:
        return bool(cls().DEBUG)

    @classmethod
    def get_embed_model(cls) -> str:
        env = os.getenv("EMBED_MODEL")
        if env:
            return env
        return EMBED_MODEL

    @classmethod
    def get_default_model(cls) -> str:
        env = os.getenv("CURRENT_MODEL")
        if env:
            return env
        if os.getenv("OPENROUTER_API_KEY"):
            return cls.AVAILABLE_MODELS[0]
        if os.getenv("HUGGINGFACE_API_KEY"):
            return cls.AVAILABLE_MODELS[0]
        return "deepseek/deepseek-v4-flash:free"

    FEATURES: ClassVar[List[str]] = [
        "Document ingestion for PDF, DOCX, TXT, MD, and URL content",
        "Text extraction and preprocessing",
        "Embedding generation using SentenceTransformers",
        "FAISS-based vector storage and similarity search",
        "Retrieval-augmented generation (RAG) over indexed documents",
        "Context-aware question answering",
        "Multi-turn conversational chat",
        "Summarization, keyword extraction, and quiz generation",
        "Gradio UI for chat, analytics, and uploads",
        "Optional webcam object detection support",
        "Optional text-to-speech via gTTS",
        "Upload and index persistence",
        "Configurable model selection through environment settings",
        "Logging and error handling",
        "Multi-modal support for text, documents, and vision inputs",
    ]

def initialize(create_dirs: bool = True) -> None:
    config = Config()
    if create_dirs:
        for path in (config.UPLOAD_DIR, config.INDEX_DIR):
            path.mkdir(parents=True, exist_ok=True)

    if not (config.OPENROUTER_API_KEY or config.HUGGINGFACE_API_KEY):
        logger.warning(
            "No OPENROUTER_API_KEY or HUGGINGFACE_API_KEY found. External model calls will be disabled."
        )

    logger.info("%s v%s initialized successfully", Config.PROJECT_NAME, Config.VERSION)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    initialize()