"""Pinned source identities. Community NF4 entries are comparison-only."""
OFFICIAL = {
    "2B": ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"),
    "4B": ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
    "8B": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"),
}
SNAPSHOTS = OFFICIAL | {
    "4B-NF4": ("unsloth/Qwen3-VL-4B-Instruct-bnb-4bit", "79cd853d0bc98bb0d67f865123eb49ef8985c2ec"),
    "8B-NF4": ("unsloth/Qwen3-VL-8B-Instruct-bnb-4bit", "10d842936325905934ea24e64325d774693f166e"),
}
