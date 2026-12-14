This project builds a fashion product recommendation system using historical purchases and product information. At the beginning of each week, it recommends products that a returning user may purchase during the following seven days. The system will first retrieve candidates and then rank them into a final recommendation list. Product descriptions and images will later provide additional information about the items. Evaluation will use chronological splits so future purchases cannot influence earlier predictions.

Who receives recommendations?	Returning users with purchase history before the request
When is a recommendation made?	At the beginning of a week
What information can it use?	Purchases strictly before that week, plus permitted product metadata
What is the target?	Unique products purchased during the following seven days
What does the system return?	Eventually, 100 candidates followed by 10 ranked recommendations
Are repeat purchases allowed?	Yes, in the main benchmark
Do we know what users viewed or clicked?	No
Is an unpurchased product a confirmed dislike?	No


For example, for a request on Monday, September 14:
- History contains purchases dated before September 14.
- Targets contain purchases from September 14 through September 20.
- September 14 purchases cannot also appear in that request’s history.
Use the interval convention start included, end excluded:

history: event_date < request_date

target: request_date <= event_date < request_date + 7 days