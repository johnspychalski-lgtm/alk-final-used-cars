# Used cars – is this offer a good deal?

Final project · Introduction to Python and ML · ALK
Team: Lena, Janek, Zuza

## Our question
What makes the price of a used Toyota Yaris or Toyota Corolla higher or lower,
and can we spot an offer that is too expensive?

## Our hypothesis (what we expect, before looking at the data)
- Price goes down with age and with mileage. We think mileage matters more than age.
- Corolla is more expensive than Yaris of the same age and mileage.
- Hybrids are more expensive than petrol cars of the same age.
- Damaged cars are much cheaper.
- Automatic gearbox adds to the price.

## Data
- Source: used car offers on otomoto.pl, picked by hand into a shared Google Sheet (no scraper).
- Car models: Toyota Yaris and Toyota Corolla only.
- Collection rule: a fixed number of offers per production year, 2004–2026, used cars only
  (otomoto filter "Używane"), one year at a time, the newest listings on 19.12.2026,
  taken in order, no skipping:
  - 2004–2008: 6 per year (3 Yaris + 3 Corolla)
  - 2009–2026: 5 per year (3 + 2, alternating which model gets 3)
- 120 offers in total: 60 Yaris and 60 Corolla.
- Columns: offer_id, link, model, price, year, mileage, engine, power, fuel, gearbox, damaged, city,
  seller (Firma / Osoba prywatna), collected_by, date
- Values were copied exactly as shown on the website (e.g. "45 900 zł", "148 000 km").
  All cleaning is done in tools.py.
- We picked every offer by hand. Claude (an AI assistant) helped type the details from the listing pages we chose into the sheet.
- No seller names, phone numbers or photos were collected.
- File: data/used_cars_raw.csv

## Who did what
- Lena: GitHub repository, README (question and hypothesis), data collection (2011–2017)
- Janek: data collection (2004–2010, part of 2016, 2018–2026), uploading the data to GitHub
- Zuza: to be added

Coding tasks: to be added.
