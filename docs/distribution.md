# Distribution and discovery

## Search Console

Use the URL-prefix property for `https://joaquimlegal.github.io/DrakeMesh/`. The Google verification HTML remains at its original path. The project cannot serve files at the host root. Google reads a host's robots directives at `https://joaquimlegal.github.io/robots.txt`, so submit the project sitemap directly in Search Console.

- [Sitemap URL](https://joaquimlegal.github.io/DrakeMesh/sitemap.xml)
- [LLM project index](https://joaquimlegal.github.io/DrakeMesh/llms.txt)
- [Canonical page](https://joaquimlegal.github.io/DrakeMesh/)

After deploying, inspect the canonical URL in Search Console, request indexing and check the sitemap's processing status. A site-restricted Google query is a separate discovery check and does not replace URL Inspection.

## PyPI publisher setup

The package builds a wheel and source distribution. The repository includes a manually invoked [publication workflow](../.github/workflows/publish-pypi.yml). Configure a [pending Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) with these values before its first run.

| Setting | Value |
| --- | --- |
| PyPI project | drakemesh |
| GitHub owner | JoaquimLegal |
| Repository | DrakeMesh |
| Workflow filename | publish-pypi.yml |
| Environment | pypi |

Run the workflow at the release tag whose version matches `pyproject.toml`. Verify the public release on PyPI before switching the site's installation examples. Once published, `uv tool install drakemesh` installs the CLI and `uv tool install 'drakemesh[mcp]'` also installs MCP support.

## Listings and list submissions

Use the canonical [GitHub repository](https://github.com/JoaquimLegal/DrakeMesh) and identify the MCP server as local stdio. It starts with `drakemesh-mcp`. Local image files, Blender and Google sign-in are supplied by the person using it. Only offer a remote endpoint if one has been deployed.

| Directory | Submission preparation |
| --- | --- |
| [Glama](https://glama.ai/mcp/servers) | Claim or import the GitHub project. Check the public entry before adding a backlink. |
| [Awesome MCP Servers](https://github.com/punkpeye/awesome-mcp-servers/blob/main/CONTRIBUTING.md) | Add the verified Glama backlink to DrakeMesh before submitting the one-line description in the relevant category. |
| [Awesome Blender](https://github.com/agmmnn/awesome-blender) | The proposed ageless-glory URL was unavailable. Review the current contribution rules and the AI/MCP category of this alternative. |
| [Smithery](https://smithery.ai/) | Verify current requirements for local stdio servers. Report local Blender and credential requirements. |
| [PulseMCP](https://www.pulsemcp.com/) | Use the directory's submission form. An automated request to the form returned HTTP 403. |
| [MCP.so](https://mcp.so/submit) | Submit the canonical repository URL and the local MCP summary. |

### Listing summary

> DrakeMesh is a local stdio MCP server, Python CLI and agent skill for reconstructing 3D assets from images with TripoSG or TripoSR on Google Colab T4. It supports batch jobs, photo projection into UV textures, Blender finishing, mesh inspection and editable exports. Run it with a local Colab CLI and Blender installation.

### Awesome-list entry

```markdown
- [DrakeMesh](https://github.com/JoaquimLegal/DrakeMesh) — Generate 3D meshes with a Colab T4, bake source photos into UV textures, and inspect or edit the results in Blender over a local MCP server.
```
