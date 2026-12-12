import argparse
import json
from pathlib import Path

from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession, functions as F


def unseen_movies(predictions, watched, movies):
    excluded = {movies[movie_id]["title"] for movie_id in watched}
    items = []
    for prediction in sorted(predictions, key=lambda item: (-item.rating, item.movieId)):
        movie = movies[prediction.movieId]
        if movie["title"] in excluded:
            continue
        items.append({**movie, "score": prediction.rating})
        excluded.add(movie["title"])
        if len(items) == 8:
            break
    return items


def recommendations(ratings, movies):
    history = {
        row.userId: row.movieIds
        for row in ratings.groupBy("userId").agg(F.collect_set("movieId").alias("movieIds")).collect()
    }
    model = ALS(
        userCol="userId", itemCol="movieId", ratingCol="rating", seed=20261213,
        rank=10, maxIter=10, regParam=0.1, numUserBlocks=2, numItemBlocks=2,
        nonnegative=True, blockSize=1024,
    ).fit(ratings.select("userId", "movieId", "rating"))

    items_by_user = {}
    missing = []
    for row in model.recommendForAllUsers(64).toLocalIterator():
        items = unseen_movies(row.recommendations, history[row.userId], movies)
        boundary = min(p.rating for p in row.recommendations)
        if len(items) < 8 or items[-1]["score"] == boundary:
            missing.append(row.userId)
        else:
            items_by_user[row.userId] = items
    if missing:
        subset = model.userFactors.where(F.col("id").isin(missing)).select(F.col("id").alias("userId"))
        for row in model.recommendForUserSubset(subset, len(movies)).toLocalIterator():
            items_by_user[row.userId] = unseen_movies(row.recommendations, history[row.userId], movies)

    result = []
    for user_id in sorted(history):
        items = items_by_user.get(user_id, [])
        if len(items) != 8:
            raise ValueError(f"User {user_id} has fewer than eight unseen movies with ALS factors")
        for item in items:
            item["score"] = round(item["score"], 2)
        result.append({"userId": user_id, "count": len(history[user_id]), "items": items})
    return result


def analyze(spark, source):
    reader = spark.read.option("header", True).option("escape", '"').option("mode", "FAILFAST")
    movie_rows = reader.schema("movieId INT, title STRING, genres STRING").csv(f"{source}/movies.csv")
    movies = movie_rows.withColumn(
        "genres", F.when(F.col("genres") != "(no genres listed)", F.split("genres", r"\|"))
        .otherwise(F.array().cast("array<string>")),
    ).cache()
    ratings = reader.schema("userId INT, movieId INT, rating DOUBLE, timestamp LONG").csv(f"{source}/ratings.csv").cache()
    movie_details = {row.movieId: {"title": row.title, "genres": row.genres} for row in movies.collect()}
    totals = ratings.agg(F.count("*").alias("ratings"), F.avg("rating").alias("average")).first()

    rating_counts = ratings.groupBy("rating").count().orderBy("rating")
    genre_counts = movies.select(F.explode("genres").alias("genre")).groupBy("genre").count()
    genre_counts = genre_counts.orderBy(F.desc("count"), "genre")
    years = ratings.select(F.year(F.from_unixtime("timestamp")).alias("year")).groupBy("year").count().orderBy("year")
    popular = ratings.groupBy("movieId").agg(F.count("*").alias("count"), F.avg("rating").alias("average"))
    popular = popular.orderBy(F.desc("count"), "movieId").limit(15)
    rows = recommendations(ratings, movie_details)

    return {
        "meta": {
            "movies": len(movie_details), "users": len(rows), "ratings": totals.ratings,
            "average": round(totals.average, 2),
        },
        "ratingCounts": [row.asDict() for row in rating_counts.collect()],
        "genres": [row.asDict() for row in genre_counts.collect()],
        "years": [row.asDict() for row in years.collect()],
        "popular": [
            {**movie_details[row.movieId], "count": row["count"], "average": round(row.average, 2)}
            for row in popular.collect()
        ],
        "recommendations": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.input if args.input.startswith(("hdfs://", "file:")) else Path(args.input).resolve().as_uri()
    spark = (SparkSession.builder.appName("MovieLens Analysis")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", "4")
             .getOrCreate())
    try:
        result = analyze(spark, source.rstrip("/"))
    finally:
        spark.stop()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
