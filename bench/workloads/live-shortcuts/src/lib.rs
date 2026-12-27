mod keys;

pub fn describe(action: &str) -> String {
    match keys::shortcut(action) {
        Some(value) => format!("{action} uses key {value}"),
        None => format!("{action} is unassigned"),
    }
}
