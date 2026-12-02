# NaKo landmark viewer

A static, password-protected web viewer that shows, for each NaKo sample hip, the bone meshes (femur,
hip bone, acetabulum), the landmarks the five hip measurements are computed from, and the values.
It needs no server: it opens from `file://` and works on any static host.

The measurements are CCD, head-line femoral antetorsion, acetabular anteversion, projected
center-edge angle and projected femoral offset. Landmarks and values come from the same computation
(`morphometry.measurements.hip.get_*_landmarks`, returning `HipLandmarks`); the export refuses a case
whose numbers do not check out (below).

## Export

```
OUT=/home/simon/Data/NaKo_sample/viewer          # the default --out; any directory outside the repo
venv/bin/python scripts/export_nako_viewer.py --out "$OUT" \
    [--segmentations DIR] [--eval XLSX] [--cases ID ...] [--workers N]
```

The password is prompted twice (`getpass`); this is the recipe to use, because nothing reaches the
shell history. It is never accepted on the command line. For tests and CI the export instead reads
`NAKO_VIEWER_PASSWORD`; set it without typing it into a command line, e.g.
`read -s NAKO_VIEWER_PASSWORD && export NAKO_VIEWER_PASSWORD` (and `unset` it afterwards) — never
`NAKO_VIEWER_PASSWORD=secret python …`, which records the password in the history.
`--out` must lie outside the repository (the export refuses otherwise: `plain/` is unencrypted, names
the case ids, and is not git-ignored). Output:

- `plain/case_NN.json` — **unencrypted** payloads for inspection. **Never publish this directory.**
- `site/` — `index.html`, `viewer.js`, `core.js`, `style.css`, `vendor/` and `data/` (`index.js`,
  `case_NN.js`, each encrypted). Deleted and rewritten on every run, so no file under an old salt survives.

Encryption is PBKDF2-SHA-256 (600 000 iterations, random salt) into AES-256-GCM with a fresh IV per
file, decrypted in the browser with WebCrypto. `NAKO_VIEWER_ITERATIONS` lowers the count for tests only;
it is refused unless `NAKO_VIEWER_ALLOW_WEAK_KDF_FOR_TESTS=1` is also set.

Per-case checks (a failure skips the case and makes the exit code non-zero): (a) values equal a fresh
`calculate_*` call made as `process_nako.py` makes it (determinism, not independent evidence);
(b) values match the published `eval.xlsx` within 0.05; (c) values recomputed from the exported
physical points match (1e-3); (d) every point lies in its side's image half (a femur landmark outside
the femur label is only a warning). Meshes are decimated to budgets of 28k / 12k / 12k faces.

**The run log maps `case_NN` to the case id, which the site hides. Do not publish the log.**

Full 60-case run (2026-12-02): 60/60 passed, 111 s, about 80 MB in `site/data` (about 1.4 MB per case).

## Open locally

Open `site/index.html` in a browser (double-click works) and enter the password.

## Ship as a zip

```
cd "$OUT" && zip -r nako_viewer.zip site
```

## Publish on GitHub Pages

The publishable folder goes to an orphan `gh-pages` branch, force-pushed each time so old ciphertexts
do not accumulate in its history. `main` holds only code. Do this only deliberately.

```
OUT=/home/simon/Data/NaKo_sample/viewer           # the export's --out
GHP=$(mktemp -d)                                  # a fresh, private, empty worktree directory
git worktree add --detach "$GHP" && cd "$GHP"
git checkout --orphan gh-pages && git rm -rf .
cp -r "$OUT"/site/* . && touch .nojekyll         # site/ only -- never plain/
git add -A && git commit -m "NaKo landmark viewer"
git push --force origin gh-pages
gh api -X POST repos/swestfechtel/morphometry/pages -f 'source[branch]=gh-pages' -f 'source[path]=/'
cd - && git worktree remove "$GHP"
```

## Security notes

- The ciphertext is public once published, and stays public wherever it was copied; deleting or
  force-pushing later does not recall what was already fetched.
- Anyone with the password can decrypt and keep the data.
- The protection is exactly the password's strength (brute force against a leaked ciphertext is only
  slowed by the PBKDF2 cost). Use a long random passphrase.
- Whether publishing encrypted NaKo-derived data is allowed under the NaKo data-use agreement is for the
  data owner to check before publishing.

## Tests

```
node --test 'viewer/tests/*.test.js'     # quoted glob needed on Node 22
venv/bin/python -m pytest tests/viewer   # Playwright smoke: synthetic site, and the real export if present
```
