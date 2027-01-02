use crate::rules::RollRule;

fn day_of_week(year: i32, month: i32, day: i32) -> i32 {
    const OFFSETS: [i32; 12] = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4];
    let y = if month < 3 { year - 1 } else { year };
    (y + y / 4 - y / 100 + y / 400 + OFFSETS[(month - 1) as usize] + day) % 7
}

pub fn third_wednesday(contract_month: u32) -> i32 {
    let (year, month) = ((contract_month / 100) as i32, (contract_month % 100) as i32);
    let first_wednesday = 1 + (3 - day_of_week(year, month, 1)).rem_euclid(7);
    year * 10_000 + month * 100 + first_wednesday + 14
}

pub fn roll_date(rule: RollRule, contract_month: u32, days_before_expiry: i32) -> i32 {
    match rule {
        RollRule::BeforeThirdWednesday => third_wednesday(contract_month) - days_before_expiry,
        RollRule::DayOfMonth(day) => contract_month as i32 * 100 + day,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_third_wednesday() {
        assert_eq!(third_wednesday(201705), 20170517);
        assert_eq!(third_wednesday(202504), 20250416);
        assert_eq!(third_wednesday(202401), 20240117);
        assert_eq!(roll_date(RollRule::BeforeThirdWednesday, 202504, 2), 20250414);
        assert_eq!(roll_date(RollRule::DayOfMonth(15), 200804, 2), 20080415);
    }
}
