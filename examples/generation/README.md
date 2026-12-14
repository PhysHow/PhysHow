# From a request to a simulation

These short requests use three wikiHow topics.

| Request | Topic |
|---|---|
| [Cabinet hinges](cabinet-hinges/request.md) | [Adjust Euro Style Cabinet Hinges](https://www.wikihow.com/Adjust-Euro-Style-Cabinet-Hinges) |
| [Recliner](recliner/request.md) | [Adjust a Recliner Chair](https://www.wikihow.com/Adjust-a-Recliner-Chair) |
| [Shower rod](shower-rod/request.md) | [Hang a Shower Curtain Rod](https://www.wikihow.com/Hang-a-Shower-Curtain-Rod) |

Follow the [generator setup](../../generation/README.md) and run from the repository root (the default `work` directory in `generation/runtime.example.toml` is `~/physhow-work`).

```bash
name=cabinet-hinges
python -m generation.launch build "examples/generation/$name"
cat ~/physhow-work/envs/"$name"/results/checks.json
```
