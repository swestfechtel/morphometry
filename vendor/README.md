# Vendored third-party code

Downloaded unmodified with `curl -fsSL` on 2026-12-02. These files are pinned to the exact version below.
Do not upgrade them casually: r147 is one of the last releases that still ships the classic (non-module)
`build/three.min.js` and `examples/js/` builds, which load as plain `<script>` tags from `file://`.

| file | source | version | sha256 |
|---|---|---|---|
| `three.min.js` | https://cdn.jsdelivr.net/npm/three@0.147.0/build/three.min.js | three.js r147 (npm 0.147.0) | `f34446bf875b5fb0dcd93819ffe1d9e182d46634ee855f5d904c6c4ac7cdbc95` |
| `OrbitControls.js` | https://cdn.jsdelivr.net/npm/three@0.147.0/examples/js/controls/OrbitControls.js | three.js r147 (npm 0.147.0) | `b4c6e53f98538535b11fd6655627d47fb5877b3ad972568bff0a7026c4b6d5c4` |

Verify with `sha256sum three.min.js OrbitControls.js`.

## Licence

three.js is distributed under the MIT licence:

> The MIT License
>
> Copyright © 2010-2022 three.js authors
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in
> all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
> THE SOFTWARE.
