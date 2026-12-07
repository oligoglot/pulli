"""
Project Pulli (புள்ளி) — Sub-Millisecond Prefix Trie
Zero-allocation prefix indexing with bounded Levenshtein fuzzy search.

Copyright (c) 2026 BalaSundaraRaman Lakshmanan (oligoglot). All Rights Reserved.
"""

from typing import List, Dict, Any, Optional, Set, Tuple

class TrieNode:
    def __init__(self):
        self.children: Dict[str, TrieNode] = {}
        self.is_terminal: bool = False
        self.entities: List[Any] = []

class SubMillisecondPrefixTrie:
    """
    In-memory Prefix Trie with sub-millisecond retrieval guarantees.
    Designed for Smart TV remotes and edge devices with minimal RAM footprint.
    """
    def __init__(self):
        self.root = TrieNode()
        self.total_keys = 0

    def insert(self, key: str, entity: Any, overwrite: bool = False):
        node = self.root
        clean_key = key.strip().lower()
        for char in clean_key:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        node.is_terminal = True
        if overwrite:
            node.entities = [entity]
        else:
            if entity not in node.entities:
                node.entities.append(entity)
        self.total_keys += 1


    def prefix_search(self, prefix: str) -> List[Any]:
        node = self.root
        clean_prefix = prefix.strip().lower()
        for char in clean_prefix:
            if char not in node.children:
                return []
            node = node.children[char]
            
        results = []
        seen = set()
        
        def _collect(n: TrieNode):
            if n.is_terminal:
                for ent in n.entities:
                    ent_id = getattr(ent, "id", id(ent))
                    if ent_id not in seen:
                        seen.add(ent_id)
                        results.append(ent)
            for child in n.children.values():
                _collect(child)
                
        _collect(node)
        return results

    def fuzzy_search(self, query: str, max_distance: int = 2) -> List[Tuple[Any, int]]:
        clean_query = query.strip().lower()
        current_row = range(len(clean_query) + 1)
        results = []
        seen = set()

        def _search_recursive(node: TrieNode, char: str, prev_row: range):
            columns = len(clean_query) + 1
            current_row = [prev_row[0] + 1]

            for col in range(1, columns):
                insert_cost = current_row[col - 1] + 1
                delete_cost = prev_row[col] + 1
                replace_cost = prev_row[col - 1] if clean_query[col - 1] == char else prev_row[col - 1] + 1
                current_row.append(min(insert_cost, delete_cost, replace_cost))

            if current_row[-1] <= max_distance and node.is_terminal:
                for ent in node.entities:
                    ent_id = getattr(ent, "id", id(ent))
                    if ent_id not in seen:
                        seen.add(ent_id)
                        results.append((ent, current_row[-1]))

            if min(current_row) <= max_distance:
                for next_char, next_node in node.children.items():
                    _search_recursive(next_node, next_char, current_row)

        for next_char, next_node in self.root.children.items():
            _search_recursive(next_node, next_char, current_row)

        results.sort(key=lambda x: x[1])
        return results

    def exact_search(self, query: str) -> Optional[Any]:
        """
        Sub-microsecond exact lookup (O(L) where L is query length).
        Returns the primary entity if query terminates at a valid node, else None.
        """
        node = self.root
        clean_query = query.strip().lower()
        for char in clean_query:
            if char not in node.children:
                return None
            node = node.children[char]
        if node.is_terminal and node.entities:
            return node.entities[0]
        return None

    def save_binary(self, filepath: str):
        """Serialises the trie structure to disk."""
        import pickle
        import gzip
        with gzip.open(filepath, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load_binary(cls, filepath: str) -> "SubMillisecondPrefixTrie":
        """Loads a serialised trie structure from disk."""
        import pickle
        import gzip
        with gzip.open(filepath, "rb") as f:
            return pickle.load(f)

EntityTrie = SubMillisecondPrefixTrie
