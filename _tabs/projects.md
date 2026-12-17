---
layout: page
title: Projects
icon: fas fa-code
order: 3
---

<div id="post-list" class="flex-grow-1 px-xl-1">

{% assign projects = site.projects | sort: "order" %}

{% for project in projects %}

<article class="card-wrapper card">

  <a href="{{ project.url | relative_url }}" class="post-preview row g-0">

    <div class="col-12">
      <div class="card-body d-flex flex-column">

        <h2 class="card-title my-2">
          {{ project.title }}
        </h2>

        <div class="card-text content mt-0 mb-3">
          <p>{{ project.description }}</p>
        </div>

        <div class="post-meta">
          <span>{{ project.category }}</span>
        </div>

        {% if project.technologies %}
        <div class="mt-2">
          {% for tech in project.technologies %}
            <span class="badge text-bg-secondary">{{ tech }}</span>
          {% endfor %}
        </div>
        {% endif %}

      </div>
    </div>

  </a>

</article>

{% endfor %}

</div>
