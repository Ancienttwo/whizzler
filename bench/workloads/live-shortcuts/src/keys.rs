pub fn shortcut(action: &str) -> Option<u16> {
    match action {
        "open" => Some(42),
        "save" => Some(7),
        _ => None,
    }
}
