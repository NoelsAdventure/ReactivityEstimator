# Local edits to the upstream clones

`stars/`, `human-scene-transformer/` and `scand-hst/third_party/multi-transmotion/` are cloned from upstream (see the root README). These patches hold the edits we made on top of the listed commits (uncommitted in the clones on 2026-12-02).

| Patch | Clone | Base commit | What it changes |
|---|---|---|---|
| `stars-local-changes.patch` | `stars/` (ut-amrl/stars) | 13d840c | adds `stars/CLAUDE.md`; edits the `container` launcher |
| `human-scene-transformer-local-changes.patch` | `human-scene-transformer/` | f60bc7f | edits `jrdb_preprocess_{train,test}.py` |

Apply after cloning: `git -C stars apply ../patches/stars-local-changes.patch` (and likewise for `human-scene-transformer`).
The SCAND CODa-16 build patch lives with its notes in `scand-hst/third_party/`.
