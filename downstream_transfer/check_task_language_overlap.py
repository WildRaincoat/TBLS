"""Check candidate task language availability for Exp6 planning."""

from __future__ import annotations

from datasets import get_dataset_config_names, load_dataset


XNLI_LANGS = {
    "English": "en",
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Greek": "el",
    "Bulgarian": "bg",
    "Russian": "ru",
    "Arabic": "ar",
    "Hindi": "hi",
    "Swahili": "sw",
    "Thai": "th",
    "Turkish": "tr",
    "Vietnamese": "vi",
    "Chinese": "zh",
}

UD_CANDIDATES = {
    "English": ["en_ewt", "en_gum", "en_lines"],
    "French": ["fr_gsd", "fr_partut", "fr_sequoia"],
    "Spanish": ["es_ancora", "es_gsd"],
    "German": ["de_gsd", "de_hdt"],
    "Greek": ["el_gdt"],
    "Bulgarian": ["bg_btb"],
    "Russian": ["ru_syntagrus", "ru_gsd", "ru_taiga"],
    "Arabic": ["ar_padt", "ar_nyuad"],
    "Hindi": ["hi_hdtb"],
    "Swahili": ["swl_sslc", "swl_mwtt", "swl_yal", "sw_pud", "sw_kiswahili"],
    "Thai": ["th_pud"],
    "Turkish": ["tr_imst", "tr_boun", "tr_gb"],
    "Vietnamese": ["vi_vtb"],
    "Chinese": ["zh_gsd", "zh_hk", "zh_cfl"],
}


def main() -> None:
    print("getting UD configs...")
    ud_configs = set(get_dataset_config_names("universal-dependencies/universal_dependencies", trust_remote_code=True))
    print("UD config count", len(ud_configs))
    for lang, cands in UD_CANDIDATES.items():
        hits = [c for c in cands if c in ud_configs]
        prefix = sorted([c for c in ud_configs if c.startswith(XNLI_LANGS[lang] + "_")])[:10]
        chosen = hits[0] if hits else (prefix[0] if prefix else None)
        status = "no_config"
        sizes = ""
        if chosen:
            try:
                ds = load_dataset("universal-dependencies/universal_dependencies", chosen, trust_remote_code=True)
                status = "ok"
                sizes = {k: len(v) for k, v in ds.items()}
            except Exception as exc:
                status = f"load_failed:{type(exc).__name__}:{str(exc)[:120]}"
        print(lang, chosen, status, sizes, "prefix=", prefix)


if __name__ == "__main__":
    main()
