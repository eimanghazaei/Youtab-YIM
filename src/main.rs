fn main() -> Result<(), &'static str> {
    yim::cli::run(std::io::stdin().lock(), std::io::stdout().lock())
}
