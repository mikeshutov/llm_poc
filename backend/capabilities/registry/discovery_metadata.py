from __future__ import annotations

from dataclasses import dataclass
from capabilities.registry.constants import (
    TOOL_CATEGORY_BOOKS,
    TOOL_CATEGORY_CALENDAR,
    TOOL_CATEGORY_FINANCE,
    TOOL_CATEGORY_KNOWLEDGE,
    TOOL_CATEGORY_LANGUAGE,
    TOOL_CATEGORY_LOCATION,
    TOOL_CATEGORY_MATH,
    TOOL_CATEGORY_PRODUCTS,
    TOOL_CATEGORY_WEATHER,
    TOOL_CATEGORY_WORKSPACE,
    TOOL_CATEGORY_WRITING,
    TOOL_DISCOVERY_CATEGORY_ASSETS,
    TOOL_DISCOVERY_CATEGORY_CODE_EXECUTION,
    TOOL_DISCOVERY_CATEGORY_FILE_MANAGEMENT,
    TOOL_DISCOVERY_CATEGORY_INTERNAL_PRODUCTS,
    TOOL_DISCOVERY_CATEGORY_MAGIC,
    TOOL_DISCOVERY_CATEGORY_MEMORIES,
    TOOL_DISCOVERY_CATEGORY_NEWS,
    TOOL_DISCOVERY_CATEGORY_RECIPES,
    TOOL_DISCOVERY_CATEGORY_UPLOADED_FILES,
    TOOL_DISCOVERY_CATEGORY_USER_PROFILE,
    TOOL_DISCOVERY_CATEGORY_WEB_SEARCH,
    TOOL_NAME_GENERIC_WEB_SEARCH,
    TOOL_NAME_WEB_FETCH,
    TOOL_NAME_CALCULATE,
    TOOL_NAME_CODE_EXECUTE,
    TOOL_NAME_COUNTRY_LOOKUP,
    TOOL_NAME_DEFINE_WORD,
    TOOL_NAME_EXCHANGE_RATES_LOOKUP,
    TOOL_NAME_FIND_PRODUCTS,
    TOOL_NAME_FILE_DELETE,
    TOOL_NAME_FILE_EDIT,
    TOOL_NAME_GET_FILE_BY_ID,
    TOOL_NAME_FILE_PROMOTE,
    TOOL_NAME_FILE_READ,
    TOOL_NAME_FILE_SEARCH,
    TOOL_NAME_FILE_WRITE,
    TOOL_NAME_GET_CALLER_LOCATION,
    TOOL_NAME_GET_CRYPTO_HISTORICAL_PRICES,
    TOOL_NAME_GET_CRYPTO_MARKETS,
    TOOL_NAME_GET_MEMORY_DETAIL,
    TOOL_NAME_GET_STOCK_PRICE,
    TOOL_NAME_GET_WEATHER,
    TOOL_NAME_GET_WORLD_TIME,
    TOOL_NAME_HN_SEARCH,
    TOOL_NAME_LIST_PRODUCT_CATEGORIES,
    TOOL_NAME_LOOKUP_EVIDENCE,
    TOOL_NAME_NEWS_SEARCH,
    TOOL_NAME_PUBLIC_HOLIDAYS_LOOKUP,
    TOOL_NAME_SEARCH_ASSET_DETAILS,
    TOOL_NAME_SEARCH_BOOKS,
    TOOL_NAME_SEARCH_COCKTAILS,
    TOOL_NAME_STRUCTURED_FACTS_LOOKUP,
    TOOL_NAME_SEARCH_MAGIC_CARDS,
    TOOL_NAME_SEARCH_MEMORIES,
    TOOL_NAME_SEARCH_RECIPES,
    TOOL_NAME_GET_MAGIC_CARD_RULINGS,
    TOOL_NAME_GET_COMMANDER_CARDS,
    TOOL_NAME_GET_COMMANDER_DETAILS,
    TOOL_NAME_WIKIPEDIA_SEARCH,
    TOOL_NAME_USER_MANAGEMENT,
)


@dataclass(frozen=True)
class ToolDiscoveryMetadata:
    title: str
    category: str
    description: str
    scope_terms: tuple[str, ...] = ()
    version: int = 3

    def embedding_text(self, tool_name: str) -> str:
        parts = [tool_name, self.title, self.category, self.description]
        if self.scope_terms:
            parts.append("Scope: " + ", ".join(self.scope_terms))
        return "\n".join(parts)


DISCOVERY_METADATA: dict[str, ToolDiscoveryMetadata] = {
    TOOL_NAME_FIND_PRODUCTS: ToolDiscoveryMetadata("Product search", TOOL_CATEGORY_PRODUCTS, "Search internal catalog products, external shopping results, or both using an explicit source.", ("catalog", "inventory", "web shopping", "price"), version=4),
    TOOL_NAME_LIST_PRODUCT_CATEGORIES: ToolDiscoveryMetadata("Internal product category lookup", TOOL_DISCOVERY_CATEGORY_INTERNAL_PRODUCTS, "List categories available in the internal product catalog.", ("catalog", "categories")),
    TOOL_NAME_GET_WEATHER: ToolDiscoveryMetadata("Weather lookup", TOOL_CATEGORY_WEATHER, "Retrieve current, forecast, or historical monthly weather conditions for a city or location.", ("temperature", "wind", "conditions", "forecast", "historical weather")),
    TOOL_NAME_EXCHANGE_RATES_LOOKUP: ToolDiscoveryMetadata("Currency exchange rates", TOOL_CATEGORY_FINANCE, "Retrieve latest, historical-date, or date-range exchange rates between currencies."),
    TOOL_NAME_GET_STOCK_PRICE: ToolDiscoveryMetadata("Stock market price lookup", TOOL_CATEGORY_FINANCE, "Retrieve current stock prices and basic market data by ticker."),
    TOOL_NAME_GET_CRYPTO_MARKETS: ToolDiscoveryMetadata("Cryptocurrency market lookup", TOOL_CATEGORY_FINANCE, "Retrieve cryptocurrency prices, market caps, volume, and market changes."),
    TOOL_NAME_GET_CRYPTO_HISTORICAL_PRICES: ToolDiscoveryMetadata("Historical cryptocurrency prices", TOOL_CATEGORY_FINANCE, "Retrieve historical cryptocurrency prices for an inclusive date range."),
    TOOL_NAME_GENERIC_WEB_SEARCH: ToolDiscoveryMetadata("Web page discovery", TOOL_DISCOVERY_CATEGORY_WEB_SEARCH, f"Discover available public web pages, URLs, and search snippets. Use {TOOL_NAME_WEB_FETCH} to retrieve detailed page content.", ("internet", "web pages", "research", "authoritative sources", "references", "reports", "statistics", "publications"), version=5),
    TOOL_NAME_WEB_FETCH: ToolDiscoveryMetadata("Web page fetch", TOOL_DISCOVERY_CATEGORY_WEB_SEARCH, "Fetch a specific web page or PDF, save it as a managed Markdown file, and return its metadata; use file_search or file_read to inspect the saved content.", ("internet", "web pages", "article details", "PDF extraction"), version=6),
    TOOL_NAME_NEWS_SEARCH: ToolDiscoveryMetadata("Current news search", TOOL_DISCOVERY_CATEGORY_NEWS, "Search current news stories and article overviews.", ("breaking news", "recent events")),
    TOOL_NAME_WIKIPEDIA_SEARCH: ToolDiscoveryMetadata("Wikipedia search", TOOL_CATEGORY_KNOWLEDGE, "Search Wikipedia pages and retrieve short article summaries."),
    TOOL_NAME_STRUCTURED_FACTS_LOOKUP: ToolDiscoveryMetadata("Structured knowledge lookup", TOOL_CATEGORY_KNOWLEDGE, "Retrieve stable entity and relationship facts from Wikidata using structured queries.", ("SPARQL", "facts", "entities")),
    TOOL_NAME_HN_SEARCH: ToolDiscoveryMetadata("Hacker News search", TOOL_DISCOVERY_CATEGORY_NEWS, "Search Hacker News stories, comments, and discussions."),
    TOOL_NAME_COUNTRY_LOOKUP: ToolDiscoveryMetadata("Country information lookup", TOOL_CATEGORY_KNOWLEDGE, "Retrieve country details such as capital, region, population, currencies, and languages."),
    TOOL_NAME_PUBLIC_HOLIDAYS_LOOKUP: ToolDiscoveryMetadata("Public holiday lookup", TOOL_CATEGORY_CALENDAR, "Retrieve official public holidays for a country and year, optionally filtered to a province or state.", ("province", "state", "subdivision")),
    TOOL_NAME_GET_WORLD_TIME: ToolDiscoveryMetadata("World time lookup", TOOL_CATEGORY_CALENDAR, "Retrieve the current local date and time for an IANA timezone."),
    TOOL_NAME_GET_CALLER_LOCATION: ToolDiscoveryMetadata("Caller location lookup", TOOL_CATEGORY_LOCATION, "Retrieve the caller's approximate country, region, city, timezone, and coordinates from IP location."),
    TOOL_NAME_SEARCH_BOOKS: ToolDiscoveryMetadata("Book catalog search", TOOL_CATEGORY_BOOKS, "Search the Open Library catalog by book title, author, subject, or keyword."),
    TOOL_NAME_DEFINE_WORD: ToolDiscoveryMetadata("Word definition lookup", TOOL_CATEGORY_LANGUAGE, "Retrieve definitions, parts of speech, examples, synonyms, and antonyms for an English word."),
    TOOL_NAME_SEARCH_RECIPES: ToolDiscoveryMetadata("Recipe search", TOOL_DISCOVERY_CATEGORY_RECIPES, "Search recipes by name or keyword, including ingredients, categories, cuisine areas, and cooking instructions."),
    TOOL_NAME_SEARCH_COCKTAILS: ToolDiscoveryMetadata("Cocktail recipe search", TOOL_DISCOVERY_CATEGORY_RECIPES, "Search cocktail recipes by name or keyword, including ingredients, classifications, glass types, and instructions."),
    TOOL_NAME_CALCULATE: ToolDiscoveryMetadata("Mathematical calculation", TOOL_CATEGORY_MATH, "Evaluate arithmetic expressions and mathematical functions.", version=4),
    TOOL_NAME_CODE_EXECUTE: ToolDiscoveryMetadata("Sandboxed code execution", TOOL_DISCOVERY_CATEGORY_CODE_EXECUTION, "Execute Python code in an isolated Docker sandbox with no network access and resource limits. Explicitly selected workspace files or managed artifacts can be migrated into /workspace, and files written there persist for the current conversation.", version=3),
    TOOL_NAME_GET_COMMANDER_DETAILS: ToolDiscoveryMetadata("Commander deck details", TOOL_DISCOVERY_CATEGORY_MAGIC, "Retrieve EDHREC commander themes, deck details, and combo information."),
    TOOL_NAME_GET_COMMANDER_CARDS: ToolDiscoveryMetadata("Commander card recommendations", TOOL_DISCOVERY_CATEGORY_MAGIC, "Retrieve reranked card recommendations for a Magic: The Gathering commander."),
    TOOL_NAME_SEARCH_MAGIC_CARDS: ToolDiscoveryMetadata("Magic card search", TOOL_DISCOVERY_CATEGORY_MAGIC, "Search Scryfall for Magic: The Gathering cards by name or advanced query."),
    TOOL_NAME_GET_MAGIC_CARD_RULINGS: ToolDiscoveryMetadata("Magic card rulings", TOOL_DISCOVERY_CATEGORY_MAGIC, "Retrieve official rules rulings for a Magic: The Gathering card."),
    TOOL_NAME_GET_MEMORY_DETAIL: ToolDiscoveryMetadata("Conversation memory detail", TOOL_DISCOVERY_CATEGORY_MEMORIES, "Retrieve the exact prompt, response, or structured payload for a previously found conversation memory using the exact roundtrip UUID returned by memory_search. Do not pass a topic, title, conversation name, or search query.", version=4),
    TOOL_NAME_LOOKUP_EVIDENCE: ToolDiscoveryMetadata("Historical evidence lookup", TOOL_DISCOVERY_CATEGORY_MEMORIES, "Retrieve full evidence records by evidence ID from prior conversation context.", version=4),
    TOOL_NAME_SEARCH_MEMORIES: ToolDiscoveryMetadata("Conversation memory search", TOOL_DISCOVERY_CATEGORY_MEMORIES, "Discover relevant past conversations or search detailed exchanges within selected conversations."),
    TOOL_NAME_SEARCH_ASSET_DETAILS: ToolDiscoveryMetadata("Asset detail search", TOOL_DISCOVERY_CATEGORY_ASSETS, "Search the contents of a known asset for specific details or passages.", ("asset content", "known asset")),
    TOOL_NAME_GET_FILE_BY_ID: ToolDiscoveryMetadata("Retrieve uploaded file", TOOL_DISCOVERY_CATEGORY_UPLOADED_FILES, "Retrieve metadata and a content preview for a known uploaded file.", ("file ID", "document preview", "known file")),
    TOOL_NAME_FILE_SEARCH: ToolDiscoveryMetadata("Search files", TOOL_DISCOVERY_CATEGORY_FILE_MANAGEMENT, "Search conversation workspace files and managed artifacts by regular expression and return compact file metadata only. Use file_read with options.regex to retrieve matching paragraphs. Scope can be workspace, artifact, or all.", ("find files", "workspace", "artifacts", "regex", "search file contents"), version=3),
    TOOL_NAME_FILE_READ: ToolDiscoveryMetadata("Read a workspace file", TOOL_DISCOVERY_CATEGORY_FILE_MANAGEMENT, "Read matching paragraphs from a known workspace or managed file. options.regex is required; this tool never returns the complete file.", ("read file", "file contents", "workspace", "regex"), version=5),
    TOOL_NAME_FILE_WRITE: ToolDiscoveryMetadata("Write a workspace file", TOOL_DISCOVERY_CATEGORY_FILE_MANAGEMENT, "Write UTF-8 text to a file in the current conversation workspace.", ("write file", "workspace", "source code"), version=2),
    TOOL_NAME_FILE_EDIT: ToolDiscoveryMetadata("Edit a workspace file", TOOL_DISCOVERY_CATEGORY_FILE_MANAGEMENT, "Apply a targeted text replacement to a file in the current conversation workspace.", ("modify file", "replace text", "workspace"), version=2),
    TOOL_NAME_FILE_DELETE: ToolDiscoveryMetadata("Delete a workspace file", TOOL_DISCOVERY_CATEGORY_FILE_MANAGEMENT, "Remove a file from the current conversation workspace.", ("remove file", "delete file", "workspace"), version=2),
    TOOL_NAME_FILE_PROMOTE: ToolDiscoveryMetadata("Promote a workspace file", TOOL_DISCOVERY_CATEGORY_FILE_MANAGEMENT, "Publish completed conversation workspace files as managed artifacts.", ("publish file", "artifact", "download"), version=3),
    TOOL_NAME_USER_MANAGEMENT: ToolDiscoveryMetadata("User profile management", TOOL_DISCOVERY_CATEGORY_USER_PROFILE, "Manage durable user profile information such as names, preferences, tone, and user attributes.", ("profile", "preferences", "user information")),
}

def get_tool_discovery_metadata(tool_name: str) -> ToolDiscoveryMetadata:
    try:
        return DISCOVERY_METADATA[tool_name]
    except KeyError as exc:
        raise ValueError(f"Missing discovery metadata for tool '{tool_name}'.") from exc


def validate_tool_discovery_metadata(tool_names: set[str]) -> None:
    missing = sorted(tool_names - DISCOVERY_METADATA.keys())
    if missing:
        raise ValueError(f"Missing discovery metadata for tools: {', '.join(missing)}")
