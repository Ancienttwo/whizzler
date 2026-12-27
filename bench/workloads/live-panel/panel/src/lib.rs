//! A normal local library. Only render is part of the reload contract.
mod cards;

pub fn render(input: &str) -> String {
    cards::render(input)
}
