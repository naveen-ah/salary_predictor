import matplotlib.pyplot as plt
import seaborn as sns


def salary_by_job(df):

    top_jobs = df['job_title'].value_counts().nlargest(10).index
    df_top = df[df['job_title'].isin(top_jobs)]

    plt.figure(figsize=(12,6))

    sns.boxplot(
        x='job_title',
        y='salary_in_usd',
        data=df_top
    )

    plt.xticks(rotation=45)
    plt.title("Salary Distribution by Job Title")

    plt.show()


def salary_by_experience(df):

    plt.figure(figsize=(8,5))

    sns.boxplot(
        x='experience_level',
        y='salary_in_usd',
        data=df
    )

    plt.title("Salary by Experience Level")

    plt.show()