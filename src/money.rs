//! Exact nonnegative two-decimal amounts. No conversion or payment API.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Money {
    minor: u64,
    currency: [u8; 3],
}
impl Money {
    /// Parse the current DSL amount convention without using floating point.
    pub fn parse(amount: &str, currency: &str) -> Result<Self, &'static str> {
        let (whole, part) = amount.split_once('.').ok_or("decimal amount")?;
        if whole.is_empty()
            || whole.len() > 16
            || part.len() != 2
            || !whole
                .bytes()
                .chain(part.bytes())
                .all(|b| b.is_ascii_digit())
            || currency.len() != 3
            || !currency.bytes().all(|b| b.is_ascii_uppercase())
        {
            return Err("invalid money");
        }
        let minor = whole
            .bytes()
            .chain(part.bytes())
            .fold(0u64, |acc, b| acc * 10 + u64::from(b - b'0'));
        Ok(Self {
            minor,
            currency: currency.as_bytes().try_into().map_err(|_| "currency")?,
        })
    }
    /// Return the exact count of minor units.
    pub fn minor(&self) -> u64 {
        self.minor
    }
    /// Refuse mixed currency or arithmetic overflow.
    pub fn checked_add(&self, rhs: &Self) -> Result<Self, &'static str> {
        if self.currency != rhs.currency {
            return Err("currency mismatch");
        }
        Ok(Self {
            minor: self.minor.checked_add(rhs.minor).ok_or("amount overflow")?,
            currency: self.currency,
        })
    }
}
