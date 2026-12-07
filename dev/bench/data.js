window.BENCHMARK_DATA = {
  "lastUpdate": 1796641497085,
  "repoUrl": "https://github.com/tucanos/tucanos",
  "entries": {
    "tucanos mesh benchmark": [
      {
        "commit": {
          "author": {
            "email": "garnaudxavier@gmail.com",
            "name": "Xavier Garnaud",
            "username": "xgarnaud"
          },
          "committer": {
            "email": "xgarnaud@gmail.com",
            "name": "xgarnaud",
            "username": "xgarnaud"
          },
          "distinct": true,
          "id": "a7b1a908773b0f9795cf29390fa60d1c75472358",
          "message": "bench: add gihub action benchmark",
          "timestamp": "2026-12-04T17:24:23+01:00",
          "tree_id": "2d464a709aadfa69a3a7513d13ceedea02606f7e",
          "url": "https://github.com/tucanos/tucanos/commit/a7b1a908773b0f9795cf29390fa60d1c75472358"
        },
        "date": 1796401683909,
        "tool": "cargo",
        "benches": [
          {
            "name": "mesh_ops_64/all_faces",
            "value": 68375077,
            "range": "± 4782692",
            "unit": "ns/iter"
          },
          {
            "name": "mesh_ops_64/edges",
            "value": 9839799,
            "range": "± 370920",
            "unit": "ns/iter"
          },
          {
            "name": "mesh_ops_64/fix",
            "value": 132779247,
            "range": "± 4519609",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_64/gradient_l2proj",
            "value": 21958984,
            "range": "± 283432",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_64/gradient_ls_linear",
            "value": 41571345,
            "range": "± 1088807",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_64/gradient_ls_quadratic",
            "value": 108414105,
            "range": "± 1419541",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_64/hessian_l2proj",
            "value": 39109122,
            "range": "± 582594",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_64/hessian_ls_quadratic",
            "value": 94584745,
            "range": "± 1057649",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "garnaudxavier@gmail.com",
            "name": "xgarnaud",
            "username": "xgarnaud"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "dd7a266fd47d6e6d627def14cb3c4eaa216ffcb9",
          "message": "bench: label benchmark groups with the actual mesh size (#269)",
          "timestamp": "2026-12-06T10:53:53+01:00",
          "tree_id": "a14b94801368f97d60eefb6299bde5c9f9b1d8bf",
          "url": "https://github.com/tucanos/tucanos/commit/dd7a266fd47d6e6d627def14cb3c4eaa216ffcb9"
        },
        "date": 1796551008993,
        "tool": "cargo",
        "benches": [
          {
            "name": "mesh_ops_32/all_faces",
            "value": 71259251,
            "range": "± 2788359",
            "unit": "ns/iter"
          },
          {
            "name": "mesh_ops_32/edges",
            "value": 9893797,
            "range": "± 199968",
            "unit": "ns/iter"
          },
          {
            "name": "mesh_ops_32/fix",
            "value": 139361229,
            "range": "± 5274058",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/gradient_l2proj",
            "value": 22010068,
            "range": "± 428226",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/gradient_ls_linear",
            "value": 41837244,
            "range": "± 332073",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/gradient_ls_quadratic",
            "value": 106580254,
            "range": "± 1769113",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/hessian_l2proj",
            "value": 38979974,
            "range": "± 244129",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/hessian_ls_quadratic",
            "value": 94601989,
            "range": "± 1864800",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "garnaudxavier@gmail.com",
            "name": "Xavier Garnaud",
            "username": "xgarnaud"
          },
          "committer": {
            "email": "xgarnaud@gmail.com",
            "name": "xgarnaud",
            "username": "xgarnaud"
          },
          "distinct": true,
          "id": "b0f57993493fba781fcce6253ee4f9d5a0d38db0",
          "message": "mesh: drop redundant values from the dense edge map",
          "timestamp": "2026-12-07T09:31:54+01:00",
          "tree_id": "289c2b16dcd62c3e3ddc01bc9ec4cec74b0a5fde",
          "url": "https://github.com/tucanos/tucanos/commit/b0f57993493fba781fcce6253ee4f9d5a0d38db0"
        },
        "date": 1796632467874,
        "tool": "cargo",
        "benches": [
          {
            "name": "mesh_ops_32/all_faces",
            "value": 20726359,
            "range": "± 1308226",
            "unit": "ns/iter"
          },
          {
            "name": "mesh_ops_32/edges",
            "value": 8068242,
            "range": "± 78293",
            "unit": "ns/iter"
          },
          {
            "name": "mesh_ops_32/fix",
            "value": 50285097,
            "range": "± 1458796",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/gradient_l2proj",
            "value": 16614954,
            "range": "± 309036",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/gradient_ls_linear",
            "value": 25355748,
            "range": "± 435424",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/gradient_ls_quadratic",
            "value": 88452223,
            "range": "± 1146517",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/hessian_l2proj",
            "value": 35036134,
            "range": "± 627859",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/hessian_ls_quadratic",
            "value": 73751336,
            "range": "± 895265",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "jeromerobert@gmx.com",
            "name": "Jérôme Robert",
            "username": "jeromerobert"
          },
          "committer": {
            "email": "jeromerobert@gmx.com",
            "name": "Jerome Robert",
            "username": "jeromerobert"
          },
          "distinct": true,
          "id": "d4f7b0dea5d92bffc46a1ccdac6db784db3b1c3e",
          "message": "fix(ci): 403 error on PR from forks",
          "timestamp": "2026-12-07T12:02:02+01:00",
          "tree_id": "f48f1433fd8934b9d45e562528c3441b301823ac",
          "url": "https://github.com/tucanos/tucanos/commit/d4f7b0dea5d92bffc46a1ccdac6db784db3b1c3e"
        },
        "date": 1796641492771,
        "tool": "cargo",
        "benches": [
          {
            "name": "mesh_ops_32/all_faces",
            "value": 23523750,
            "range": "± 1984640",
            "unit": "ns/iter"
          },
          {
            "name": "mesh_ops_32/edges",
            "value": 11849906,
            "range": "± 207632",
            "unit": "ns/iter"
          },
          {
            "name": "mesh_ops_32/fix",
            "value": 57903178,
            "range": "± 914489",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/gradient_l2proj",
            "value": 20571705,
            "range": "± 388596",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/gradient_ls_linear",
            "value": 34051466,
            "range": "± 354645",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/gradient_ls_quadratic",
            "value": 108796713,
            "range": "± 1690734",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/hessian_l2proj",
            "value": 40645063,
            "range": "± 744520",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/hessian_ls_quadratic",
            "value": 90209926,
            "range": "± 727040",
            "unit": "ns/iter"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "Alexander.Lanin@etas.com",
            "name": "Alexander Lanin",
            "username": "AlexanderLanin"
          },
          "committer": {
            "email": "jeromerobert@gmx.com",
            "name": "Jerome Robert",
            "username": "jeromerobert"
          },
          "distinct": true,
          "id": "5331611167efb822319425e9341a2f1525c87a91",
          "message": "ci: pin eclipse-score/apt-install to v1\n\napt-install's main branch is about to become v2\n(eclipse-score/apt-install#14), which renames inputs and changes how the\ncache works. v1 points at the current main, so the workflows keep\nworking unchanged until they move to v2 deliberately.",
          "timestamp": "2026-12-07T12:02:25+01:00",
          "tree_id": "c4b627ff7762b836b38849ea55f5b638aea7be2c",
          "url": "https://github.com/tucanos/tucanos/commit/5331611167efb822319425e9341a2f1525c87a91"
        },
        "date": 1796641496089,
        "tool": "cargo",
        "benches": [
          {
            "name": "mesh_ops_32/all_faces",
            "value": 14211433,
            "range": "± 468314",
            "unit": "ns/iter"
          },
          {
            "name": "mesh_ops_32/edges",
            "value": 5713759,
            "range": "± 105256",
            "unit": "ns/iter"
          },
          {
            "name": "mesh_ops_32/fix",
            "value": 38612677,
            "range": "± 2803667",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/gradient_l2proj",
            "value": 11834134,
            "range": "± 961585",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/gradient_ls_linear",
            "value": 20066950,
            "range": "± 845214",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/gradient_ls_quadratic",
            "value": 72859781,
            "range": "± 1092392",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/hessian_l2proj",
            "value": 25701201,
            "range": "± 1669845",
            "unit": "ns/iter"
          },
          {
            "name": "derivatives_32/hessian_ls_quadratic",
            "value": 58993769,
            "range": "± 2251370",
            "unit": "ns/iter"
          }
        ]
      }
    ]
  }
}