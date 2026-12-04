window.BENCHMARK_DATA = {
  "lastUpdate": 1796401685066,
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
      }
    ]
  }
}