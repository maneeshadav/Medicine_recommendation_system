-- Run one at a time:  sqlite3 -header -column database/medicine.db
-- 1 Count records
SELECT COUNT(*) FROM medicines;
-- 2 Search by name (LIKE is case-insensitive for English letters)
SELECT id, name, composition FROM medicines WHERE name LIKE 'augmentin%';
-- 3 Contains an ingredient
SELECT name FROM medicines WHERE ingredients LIKE '%azithromycin%' LIMIT 10;
-- 4 Same ingredients and strengths as medicine 1
SELECT b.name FROM medicines a JOIN medicines b
  ON a.ingredient_strength = b.ingredient_strength AND a.id <> b.id WHERE a.id = 1;
-- 5 Records per manufacturer
SELECT manufacturer, COUNT(*) AS n FROM medicines GROUP BY manufacturer ORDER BY n DESC LIMIT 10;
-- 6 Manufacturers with over 100 records
SELECT manufacturer, COUNT(*) AS n FROM medicines GROUP BY manufacturer HAVING n > 100;
-- 7 Records per dosage form
SELECT dosage_form, COUNT(*) FROM medicines GROUP BY dosage_form;
-- 8 Repeated names
SELECT LOWER(name), COUNT(*) AS n FROM medicines GROUP BY LOWER(name) HAVING n > 1;
-- 9 Combination medicines
SELECT name, composition FROM medicines WHERE ingredients LIKE '%|%' LIMIT 10;
-- 10 Insert
INSERT INTO medicines (name, composition, ingredients, ingredient_strength)
VALUES ('Demo Tablet', 'Demo (1mg)', 'demo', 'demo:1mg');
-- 11 Update
UPDATE medicines SET manufacturer = 'Demo Ltd' WHERE name = 'Demo Tablet';
-- 12 Delete
DELETE FROM medicines WHERE name = 'Demo Tablet';
-- 13 JOIN: what was searched and what it matched
SELECT e.query_text, m.name, e.match_score
FROM extracted_medicines e JOIN medicines m ON m.id = e.medicine_id;
-- 14 LEFT JOIN: uploads, even those with no match
SELECT u.id, u.uploaded_at, e.query_text
FROM prescription_uploads u LEFT JOIN extracted_medicines e ON e.upload_id = u.id;
-- 15 Three-table JOIN: recommendation history
SELECT e.query_text, m.name, r.similarity, r.rank
FROM recommendation_history r
JOIN extracted_medicines e ON e.id = r.extracted_id
JOIN medicines m ON m.id = r.candidate_id
ORDER BY r.extracted_id, r.rank;
-- 16 Average similarity of saved candidates
SELECT ROUND(AVG(similarity), 3) FROM recommendation_history;
