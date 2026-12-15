use crate::Result;
use std::{fs::File, io::Write};

/// Write a sample .stl file for a cube
pub fn write_stl_file(fname: &str) -> Result<()> {
    let cube_stl = "solid 
facet normal -1 0 0
  outer loop
    vertex 0 0 1
    vertex 0 1 0
    vertex 0 0 0
  endloop
endfacet
facet normal -1 0 0
  outer loop
    vertex 0 0 1
    vertex 0 1 1
    vertex 0 1 0
  endloop
endfacet
facet normal 1 0 0
  outer loop
    vertex 1 0 1
    vertex 1 0 0
    vertex 1 1 0
  endloop
endfacet
facet normal 1 -0 0
  outer loop
    vertex 1 0 1
    vertex 1 1 0
    vertex 1 1 1
  endloop
endfacet
facet normal 0 -1 -0
  outer loop
    vertex 1 0 1
    vertex 0 0 0
    vertex 1 0 0
  endloop
endfacet
facet normal -0 -1 0
  outer loop
    vertex 1 0 1
    vertex 0 0 1
    vertex 0 0 0
  endloop
endfacet
facet normal 0 1 0
  outer loop
    vertex 1 1 1
    vertex 1 1 0
    vertex 0 1 0
  endloop
endfacet
facet normal 0 1 0
  outer loop
    vertex 1 1 1
    vertex 0 1 0
    vertex 0 1 1
  endloop
endfacet
facet normal -0 0 -1
  outer loop
    vertex 1 1 0
    vertex 0 0 0
    vertex 0 1 0
  endloop
endfacet
facet normal 0 -0 -1
  outer loop
    vertex 1 1 0
    vertex 1 0 0
    vertex 0 0 0
  endloop
endfacet
facet normal 0 0 1
  outer loop
    vertex 1 1 1
    vertex 0 1 1
    vertex 0 0 1
  endloop
endfacet
facet normal 0 0 1
  outer loop
    vertex 1 1 1
    vertex 0 0 1
    vertex 1 0 1
  endloop
endfacet
endsolid Created by Gmsh";

    let mut file = File::create(fname)?;
    file.write_all(cube_stl.as_bytes())?;

    Ok(())
}
