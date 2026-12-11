# Third-party notices

Ippoko is MIT licensed (see `LICENSE`). It includes work from the projects below under their own licenses.

## Dexter (Steelman Labs)

- Source: https://github.com/Steelman-Labs/dexter
- License: Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0
- Model: Dexter-1 0.8B (`SteelmanLabs/Dexter-1-0.8B` on Hugging Face), also Apache License 2.0. Ippoko downloads the weights at run time and does not ship them.

`src/ippoko/pointer/model/` is a port of Dexter's model runner (`server/src/dexter_mlx`, `server/src/dexter_model`, `server/src/dexter_server`).
`src/ippoko/pointer/model/dexter_mlx/` is Dexter's MLX backbone, vendored with these changes: relative imports, numpy in place of torch for the
vision position tables, and the patch embedding's input cast read from the position embedding so the Linear layers can be quantized.
The rest of `src/ippoko/pointer/model/` rewrites Dexter's torch code in numpy. Each file derived from Dexter names its upstream file in its first line.

`tests/fixtures/pointer/fire_*.npz` are Dexter's parity fixtures (`server/tests/fixtures/parity`), and `tests/fixtures/pointer/model/` holds
configuration files from the Dexter-1 0.8B checkpoint, both unmodified.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use these files except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and
limitations under the License.
