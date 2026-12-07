"""
Project Pulli (புள்ளி) — Media Knowledge Graph & Entity Catalog
Represents grounded media entities (Cinema, Music, Artists) with multilingual script metadata.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

@dataclass
class CatalogItem:
    id: str
    title_english: str
    title_native: str
    language: str
    category: str  # 'movie', 'song', 'artist'
    year: Optional[int] = None
    search_keys: List[str] = field(default_factory=list)
    popularity_score: float = 1.0

    @property
    def title_en(self) -> str:
        return self.title_english

    @property
    def entity_type(self) -> str:
        return self.category

MediaEntity = CatalogItem

class MediaCatalog:
    """
    Built-in seed catalog of iconic South Asian cinema & music entities
    spanning Tamil, Malayalam, Manipuri, Telugu, and Hindi.
    """
    def __init__(self):
        self.items: List[CatalogItem] = [
            # --- Tamil Cinema & Music ---
            CatalogItem(
                id="tam_001",
                title_english="Thambi",
                title_native="தம்பி",
                language="Tamil",
                category="movie",
                year=2019,
                search_keys=["thambi", "tambi", "thamby", "தம்பி"],
                popularity_score=0.95
            ),
            CatalogItem(
                id="tam_002",
                title_english="Pandhu",
                title_native="பந்து",
                language="Tamil",
                category="song",
                year=2021,
                search_keys=["pandhu", "panthu", "pandu", "பந்து"],
                popularity_score=0.88
            ),
            CatalogItem(
                id="tam_003",
                title_english="Padam",
                title_native="படம்",
                language="Tamil",
                category="movie",
                year=2010,
                search_keys=["padam", "patham", "paadam", "படம்"],
                popularity_score=0.90
            ),
            CatalogItem(
                id="tam_004",
                title_english="Chithha",
                title_native="சித்தா",
                language="Tamil",
                category="movie",
                year=2023,
                search_keys=["chithha", "chitha", "sithha", "sitha", "சித்தா"],
                popularity_score=0.98
            ),
            CatalogItem(
                id="tam_005",
                title_english="Vada Chennai",
                title_native="வட சென்னை",
                language="Tamil",
                category="movie",
                year=2018,
                search_keys=["vada chennai", "vadachennai", "vada sennai", "wada chennai", "வட சென்னை"],
                popularity_score=0.99
            ),
            CatalogItem(
                id="tam_006",
                title_english="Petta",
                title_native="பேட்டை",
                language="Tamil",
                category="movie",
                year=2019,
                search_keys=["petta", "pettai", "பேட்டை"],
                popularity_score=0.95
            ),
            CatalogItem(
                id="tam_007",
                title_english="Asuran",
                title_native="அசுரன்",
                language="Tamil",
                category="movie",
                year=2019,
                search_keys=["asuran", "asuran", "அசுரன்"],
                popularity_score=0.97
            ),

            # --- Malayalam Cinema & Music ---
            CatalogItem(
                id="mal_001",
                title_english="Drishyam",
                title_native="ദൃശ്യം",
                language="Malayalam",
                category="movie",
                year=2013,
                search_keys=["drishyam", "drisyam", "drishyam 2", "ദൃശ്യം"],
                popularity_score=0.99
            ),
            CatalogItem(
                id="mal_002",
                title_english="Manichitrathazhu",
                title_native="മണിച്ചിത്രത്താഴ്",
                language="Malayalam",
                category="movie",
                year=1993,
                search_keys=["manichitrathazhu", "manichithrathazhu", "manichithratazhu", "മണിച്ചിത്രത്താഴ്"],
                popularity_score=0.98
            ),
            CatalogItem(
                id="mal_003",
                title_english="Kumbalangi Nights",
                title_native="കുമ്പളങ്ങി നൈറ്റ്സ്",
                language="Malayalam",
                category="movie",
                year=2019,
                search_keys=["kumbalangi nights", "kumbalangi", "കുമ്പളങ്ങി നൈറ്റ്സ്"],
                popularity_score=0.96
            ),

            # --- Manipuri (Meitei) Cinema & Music ---
            CatalogItem(
                id="mni_001",
                title_english="Loktak Lairembee",
                title_native="ꯂꯣꯛꯇꯥꯛ ꯂꯥꯏꯔꯦꯝꯕꯤ",
                language="Manipuri",
                category="movie",
                year=2016,
                search_keys=["loktak", "loktak lairembee", "lady of the lake", "ꯂꯣꯛꯇꯥꯛ ꯂꯥꯏꯔꯦꯝꯕꯤ"],
                popularity_score=0.92
            ),
            CatalogItem(
                id="mni_002",
                title_english="Matamgi Manipur",
                title_native="ꯃꯇꯃꯒꯤ ꯃꯅꯤꯄꯨꯔ",
                language="Manipuri",
                category="movie",
                year=1972,
                search_keys=["matamgi manipur", "matamgi", "ꯃꯇꯃꯒꯤ ꯃꯅꯤꯄꯨꯔ"],
                popularity_score=0.90
            ),

            # --- Telugu Cinema ---
            CatalogItem(
                id="tel_001",
                title_english="Baahubali",
                title_native="బాహుబలి",
                language="Telugu",
                category="movie",
                year=2015,
                search_keys=["baahubali", "bahubali", "బాహుబలి"],
                popularity_score=0.99
            ),
            CatalogItem(
                id="tel_002",
                title_english="RRR",
                title_native="రౌద్రం రణం రుధిరం",
                language="Telugu",
                category="movie",
                year=2022,
                search_keys=["rrr", "రౌద్రం రణం రుధిరం"],
                popularity_score=0.99
            ),

            # --- Hindi Cinema ---
            CatalogItem(
                id="hin_001",
                title_english="Dangal",
                title_native="दंगल",
                language="Hindi",
                category="movie",
                year=2016,
                search_keys=["dangal", "दंगल"],
                popularity_score=0.99
            )
        ]

    def get_all_items(self) -> List[CatalogItem]:
        return self.items

    def get_seed_entities(self) -> List[CatalogItem]:
        return self.items
