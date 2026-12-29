use std::io::{self, Read};
use yim::{contract::SemanticIr, validate::validate};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut data = Vec::new();
    io::stdin().take(1048577).read_to_end(&mut data)?;
    if data.len() > 1048576 {
        return Err("input too large".into());
    }
    let plan: SemanticIr = serde_json::from_slice(&data)?;
    validate(&plan)?;
    println!("{}", serde_json::to_string(&plan)?);
    Ok(())
}
