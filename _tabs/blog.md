---
layout: page
title: Blog
icon: fas fa-pen-nib
order: 4
---

<div id="post-list" class="flex-grow-1 px-xl-1">

{% assign posts = site.posts | where_exp: "post", "post.hidden != true" %}

{% for post in posts %}

<article class="card-wrapper card">
  <a href="{{ post.url | relative_url }}" class="post-preview row g-0">

    <div class="col-12">
      <div class="card-body d-flex flex-column">

        <h2 class="card-title my-2">
          {{ post.title }}
        </h2>

        <div class="card-text content mt-0 mb-3">
          <p>{{ post.excerpt | strip_html | truncate: 250 }}</p>
        </div>

        <div class="post-meta">
          <i class="far fa-calendar fa-fw me-1"></i>
          {{ post.date | date: "%d %b %Y" }}

          {% if post.categories.size > 0 %}
            <i class="far fa-folder-open fa-fw me-1"></i>
            {% for category in post.categories %}
              {{ category }}{% unless forloop.last %}, {% endunless %}
            {% endfor %}
          {% endif %}
        </div>

      </div>
    </div>

  </a>
</article>

{% endfor %}

</div>